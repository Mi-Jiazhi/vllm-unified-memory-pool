# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Differential tests: C++ worker LRU / page grouping vs the Python reference.

The C++ extension (csrc/unified_kv_lru) is a drop-in replacement on the
decode hot path, so its observable behavior must be indistinguishable from
the Python WorkerKVLRU and the torch group_pages_by_request fallback. The
fuzz test below drives both implementations through identical randomized
operation sequences and compares plan outputs and full namespace state after
every step.
"""

import ctypes
import os
import random
import sys
import time
from pathlib import Path

import pytest
import torch

from vllm.v1.unified_kv.worker_lru import (
    WorkerKVLRU,
    WorkerLRUKey,
    cpp_worker_lru_module,
)
from vllm.v1.unified_kv.worker_placement import _unique_pages_by_request

CPP = cpp_worker_lru_module()
pytestmark = [
    pytest.mark.cpu_test,
    pytest.mark.skipif(CPP is None, reason="unified_kv_lru extension not built"),
]

LAYER_A = "model.layers.0.attn"
LAYER_B = "model.layers.1.attn"


def _remap_tuple(remap):
    return (
        remap.request_id,
        remap.request_generation,
        remap.layer_name,
        remap.group_idx,
        remap.victim_logical_page_id,
        remap.logical_page_id,
        remap.target_block_id,
        remap.victim_selected,
    )


def _py_state_dump(lru: WorkerKVLRU, request_id, generation, layer_name):
    state = lru._states.get(WorkerLRUKey(request_id, generation, layer_name, 0))
    if state is None:
        return None
    return {
        "logical_to_block": dict(state.logical_to_block),
        "last_access_step": dict(state.last_access_step),
        "frequency": dict(state.frequency),
        "protected_pages": set(state.protected_pages),
        "prompt_logical_pages": state.prompt_logical_pages,
        "logical_page_count": state.logical_page_count,
        "version": state.version,
        "row_snapshot": (
            list(state.row_snapshot) if state.row_snapshot is not None else None
        ),
        "heat": dict(state.heat),
        "heat_clock": dict(state.heat_clock),
        "clock": state.clock,
        "heat_last_step": state.heat_last_step,
    }


def _cpp_state_dump(lru, request_id, generation, layer_name):
    state = lru.debug_state(request_id, generation, layer_name, 0)
    if state is None:
        return None
    return {
        "logical_to_block": dict(state["logical_to_block"]),
        "last_access_step": dict(state["last_access_step"]),
        "frequency": dict(state["frequency"]),
        "protected_pages": set(state["protected_pages"]),
        "prompt_logical_pages": state["prompt_logical_pages"],
        "logical_page_count": state["logical_page_count"],
        "version": state["version"],
        "row_snapshot": state["row_snapshot"],
        "heat": dict(state["heat"]),
        "heat_clock": dict(state["heat_clock"]),
        "clock": state["clock"],
        "heat_last_step": state["heat_last_step"],
    }


def test_writeback_specs_batch_construction_owns_vectors_and_keeps_tensor_handles():
    ids, generations, producers = ["a"], [2], [101]
    indices, lengths = [0], [3]
    table = torch.zeros((1, 3), dtype=torch.int32)
    source = torch.zeros((4, 2), dtype=torch.uint8)
    persistent = torch.zeros_like(source)
    spec = CPP.WritebackTaskSpec(
        LAYER_A,
        1,
        7,
        4,
        8,
        True,
        ids,
        generations,
        producers,
        indices,
        lengths,
        [(1, 2)],
        table,
        source,
        persistent,
    )
    assert spec.layer_name == LAYER_A and spec.group_idx == 1
    assert spec.required_fetch_seq == 7 and spec.staging_slot_base == 4
    assert spec.staging_slot_count == 8 and spec.compact_slots
    assert spec.warm_pins == [[1, 2]]
    assert spec.table_cpu.data_ptr() == table.data_ptr()
    assert spec.source_cache.data_ptr() == source.data_ptr()
    assert spec.persistent_cache.data_ptr() == persistent.data_ptr()
    ids[0], generations[0], indices[0], lengths[0] = "changed", 9, 2, 99
    assert spec.request_ids == ["a"] and spec.request_generations == [2]
    assert spec.producer_ids == [101]
    assert spec.row_indices == [0] and spec.row_lens == [3]
    ordinals, prompts, steps = [0], [12], [18]
    plan = CPP.WritebackPlanSpec(
        page_ids=table,
        remote_pages=table,
        token_to_req=table,
        is_valid=table,
        num_requests=1,
        request_ordinals=ordinals,
        prompt_lens=prompts,
        access_steps=steps,
        tokens_per_page=4,
        staging_partition=2,
    )
    assert plan.page_ids.data_ptr() == table.data_ptr()
    assert plan.remote_pages.data_ptr() == table.data_ptr()
    assert plan.num_requests == 1 and plan.tokens_per_page == 4
    assert plan.staging_partition == 2
    ordinals[0], prompts[0], steps[0] = 9, 99, 999
    assert plan.request_ordinals == [0]
    assert plan.prompt_lens == [12] and plan.access_steps == [18]
    assert CPP.WritebackTaskSpec().request_ids == []
    assert CPP.WritebackPlanSpec().num_requests == 0


def test_cpp_lru_matches_python_reference_under_randomized_workload():
    rng = random.Random(20260813)
    py_lru = WorkerKVLRU(protected_sink_pages=2)
    cpp_lru = CPP.WorkerLru(protected_sink_pages=2)

    request_ids = ["req-a", "req-b", "req-c"]
    layers = [LAYER_A, LAYER_B]
    # The harness owns the "block table mirror": each namespace's row grows
    # and mutates like a real decode row would.
    rows: dict[tuple[str, str], list[int]] = {}
    next_block = [0]
    context_pages = 24

    def row_for(request_id, layer):
        key = (request_id, layer)
        if key not in rows:
            rows[key] = [
                next_block[0] + i if rng.random() < 0.6 else -1
                for i in range(context_pages)
            ]
            next_block[0] += context_pages
        return rows[key]

    for step in range(300):
        request_id = rng.choice(request_ids)
        generation = rng.choice([0, 0, 0, 1])
        layer = rng.choice(layers)
        row = row_for(request_id, layer)
        # Occasionally grow or mutate the row; often leave it untouched so
        # the snapshot fast path triggers.
        roll = rng.random()
        if roll < 0.15:
            row.append(next_block[0] if rng.random() < 0.7 else -1)
            next_block[0] += 1
        elif roll < 0.3 and row:
            idx = rng.randrange(len(row))
            row[idx] = next_block[0] if rng.random() < 0.5 else -1
            next_block[0] += 1

        kwargs = dict(
            request_id=request_id,
            request_generation=generation,
            layer_name=layer,
            group_idx=0,
        )
        prompt_len = len(row) * 16
        py_lru.sync_row(
            **kwargs,
            block_row=row,
            prompt_len=prompt_len,
            tokens_per_page=16,
            access_step=step,
        )
        cpp_lru.sync_row(
            **kwargs,
            block_row=row,
            prompt_len=prompt_len,
            tokens_per_page=16,
            access_step=step,
        )

        selected = sorted(
            {rng.randrange(context_pages + 4) for _ in range(rng.randint(0, 12))}
        )
        py_lru.touch(**kwargs, logical_page_ids=selected, access_step=step)
        cpp_lru.touch(**kwargs, logical_page_ids=selected, access_step=step)

        misses = sorted(
            {rng.randrange(context_pages + 4) for _ in range(rng.randint(0, 8))}
        )
        pinned = (
            sorted({rng.randrange(context_pages) for _ in range(2)})
            if rng.random() < 0.2
            else []
        )
        py_remaps, py_fallback = py_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=pinned,
        )
        cpp_remaps, cpp_fallback = cpp_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=pinned,
        )
        assert [_remap_tuple(r) for r in py_remaps] == [
            _remap_tuple(r) for r in cpp_remaps
        ], f"plan divergence at step {step}"
        assert py_fallback == cpp_fallback, f"fallback divergence at step {step}"

        # Commit a random subset, mirroring the tolerant skip in the driver.
        applied_idx = [i for i in range(len(py_remaps)) if rng.random() < 0.8]
        py_lru.commit([py_remaps[i] for i in applied_idx], access_step=step)
        cpp_lru.commit([cpp_remaps[i] for i in applied_idx], access_step=step)

        if rng.random() < 0.05:
            gone = rng.choice(request_ids)
            py_lru.clear_request(gone, request_generation=None)
            cpp_lru.clear_request(gone, None)

        for req in request_ids:
            for gen in (0, 1):
                for name in layers:
                    assert _py_state_dump(py_lru, req, gen, name) == (
                        _cpp_state_dump(cpp_lru, req, gen, name)
                    ), f"state divergence at step {step}: {req}/{gen}/{name}"


def test_cpp_lru_matches_python_reference_at_decode_scale():
    """Differential fuzz at a realistic page count, stressing victim reuse.

    The primary fuzz above uses 24 context pages, which rarely forces the
    plan's incremental victim re-sort (a miss that refreshes a resident page's
    recency while candidates are already ordered). A ~740-page row — a 12k
    token prompt at 16 tokens/page — plus miss lists that overlap the selected
    set drive that path on nearly every step, which is where a stale sort key
    would surface.
    """
    rng = random.Random(20260831)
    py_lru = WorkerKVLRU(protected_sink_pages=2)
    cpp_lru = CPP.WorkerLru(protected_sink_pages=2)

    context_pages = 740
    request_ids = ["req-a", "req-b"]
    rows: dict[tuple[str, str], list[int]] = {}
    next_block = [0]

    def row_for(request_id, layer):
        key = (request_id, layer)
        if key not in rows:
            rows[key] = [
                next_block[0] + i if rng.random() < 0.9 else -1
                for i in range(context_pages)
            ]
            next_block[0] += context_pages
        return rows[key]

    for step in range(60):
        request_id = rng.choice(request_ids)
        layer = rng.choice([LAYER_A, LAYER_B])
        row = row_for(request_id, layer)
        if rng.random() < 0.2:
            idx = rng.randrange(len(row))
            row[idx] = next_block[0] if rng.random() < 0.5 else -1
            next_block[0] += 1

        kwargs = dict(
            request_id=request_id,
            request_generation=0,
            layer_name=layer,
            group_idx=0,
        )
        prompt_len = len(row) * 16
        for lru in (py_lru, cpp_lru):
            lru.sync_row(
                **kwargs,
                block_row=row,
                prompt_len=prompt_len,
                tokens_per_page=16,
                access_step=step,
            )

        # A decode step selects a sparse top-k; misses deliberately overlap it
        # so resident hits refresh recency mid-plan (the dirty re-sort path).
        selected = sorted({rng.randrange(context_pages) for _ in range(64)})
        for lru in (py_lru, cpp_lru):
            lru.touch(**kwargs, logical_page_ids=selected, access_step=step)

        misses = sorted(
            {rng.choice(selected) for _ in range(8)}
            | {rng.randrange(context_pages) for _ in range(8)}
        )
        py_remaps, py_fallback = py_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=[],
        )
        cpp_remaps, cpp_fallback = cpp_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=[],
        )
        assert [_remap_tuple(r) for r in py_remaps] == [
            _remap_tuple(r) for r in cpp_remaps
        ], f"plan divergence at step {step}"
        assert py_fallback == cpp_fallback, f"fallback divergence at step {step}"

        py_lru.commit(py_remaps, access_step=step)
        cpp_lru.commit(cpp_remaps, access_step=step)

        for req in request_ids:
            for name in (LAYER_A, LAYER_B):
                assert _py_state_dump(py_lru, req, 0, name) == (
                    _cpp_state_dump(cpp_lru, req, 0, name)
                ), f"state divergence at step {step}: {req}/{name}"


def test_cpp_lru_clear_and_validation():
    cpp_lru = CPP.WorkerLru(protected_sink_pages=1)
    with pytest.raises(ValueError, match="tokens_per_page"):
        cpp_lru.sync_row(
            request_id="req-a",
            request_generation=0,
            layer_name=LAYER_A,
            group_idx=0,
            block_row=[1],
            prompt_len=16,
            tokens_per_page=0,
            access_step=0,
        )
    with pytest.raises((ValueError, RuntimeError)):
        CPP.WorkerLru(protected_sink_pages=-1)

    cpp_lru.sync_row(
        request_id="req-a",
        request_generation=0,
        layer_name=LAYER_A,
        group_idx=0,
        block_row=[5, -1],
        prompt_len=32,
        tokens_per_page=16,
        access_step=1,
    )
    assert cpp_lru.num_states() == 1
    cpp_lru.clear_request("req-a", 0)
    assert cpp_lru.num_states() == 0


def _torch_reference_group(
    page_ids, remote_pages, token_to_req, is_valid, num_requests
):
    num_tokens = token_to_req.shape[0]
    keep = is_valid.to(torch.bool) & (token_to_req >= 0) & (token_to_req < num_requests)
    req = token_to_req.to(torch.int64)
    selected = _unique_pages_by_request(
        page_ids.reshape(num_tokens, -1), req, keep, num_requests
    )
    missed = _unique_pages_by_request(
        remote_pages.reshape(num_tokens, -1), req, keep, num_requests
    )
    return selected, missed


def _random_group_case(rng):
    num_requests = rng.randint(1, 6)
    num_tokens = rng.randint(1, 20)
    width = rng.choice([4, 8, 16])
    context_pages = rng.randint(1, 40)
    token_to_req = torch.tensor(
        [rng.randrange(num_requests + 1) for _ in range(num_tokens)],
        dtype=torch.int32,
    )
    is_valid = torch.tensor(
        [rng.random() < 0.85 for _ in range(num_tokens)], dtype=torch.bool
    )
    page_ids = torch.full((num_tokens, width), -1, dtype=torch.int32)
    remote_pages = torch.full((num_tokens, width), -1, dtype=torch.int32)
    for token in range(num_tokens):
        for col in range(width):
            if rng.random() < 0.6:
                page = rng.randrange(context_pages)
                page_ids[token, col] = page
                if rng.random() < 0.5:
                    remote_pages[token, col] = page
    return page_ids, remote_pages, token_to_req, is_valid, num_requests


def test_cpp_group_pages_matches_torch_reference_cpu():
    rng = random.Random(20260813)
    for _ in range(100):
        case = _random_group_case(rng)
        expected = _torch_reference_group(*case)
        actual = CPP.group_pages_by_request(*case)
        assert actual == expected


def test_cpp_group_page_token_counts_match_torch_reference():
    rng = random.Random(20261014)
    for _ in range(100):
        page_ids, remote_pages, token_to_req, is_valid, num_requests = (
            _random_group_case(rng)
        )
        num_tokens = token_to_req.shape[0]
        keep = is_valid & (token_to_req >= 0) & (token_to_req < num_requests)
        expected_counts: list[list[int]] = []
        expected_selected = _unique_pages_by_request(
            page_ids.reshape(num_tokens, -1),
            token_to_req.to(torch.int64),
            keep,
            num_requests,
            expected_counts,
        )
        selected, missed, counts = CPP.group_pages_by_request(
            page_ids,
            remote_pages,
            token_to_req,
            is_valid,
            num_requests,
            with_counts=True,
        )
        assert selected == expected_selected
        assert counts == expected_counts
        assert (selected, missed) == CPP.group_pages_by_request(
            page_ids, remote_pages, token_to_req, is_valid, num_requests
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cpp_group_pages_matches_torch_reference_cuda():
    rng = random.Random(20260814)
    torch.accelerator.set_device_index(0)
    for _ in range(100):
        page_ids, remote_pages, token_to_req, is_valid, num_requests = (
            _random_group_case(rng)
        )
        expected = _torch_reference_group(
            page_ids, remote_pages, token_to_req, is_valid, num_requests
        )
        actual = CPP.group_pages_by_request(
            page_ids.cuda(),
            remote_pages.cuda(),
            token_to_req.cuda(),
            is_valid.cuda(),
            num_requests,
        )
        assert actual == expected


def test_admit_worker_pages_with_cpp_lru_compact_path():
    # The admission driver is duck-typed over the LRU; run the deterministic
    # compact scenario end to end with the C++ implementation.
    from vllm.v1.unified_kv.worker_placement import admit_worker_pages

    rows = {
        ("req-a", 0, 0): [10, -1, -1, 12, 13, 14],
        ("req-b", 0, 0): [20, 21, -1, 23],
    }
    lru = CPP.WorkerLru(protected_sink_pages=0)
    slot_copy_calls = []
    patch_calls = []

    admit_worker_pages(
        layer_name="layer.0",
        num_requests=2,
        request_ids=("req-a", "req-b"),
        request_generations=(0, 0),
        prompt_lens=(96, 64),
        access_steps=(100, 50),
        page_ids=torch.tensor([[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        is_valid=torch.tensor([1, 1], dtype=torch.bool),
        tokens_per_page=16,
        worker_lru=lru,
        worker_row=lambda rid, gen, grp: rows.get((rid, gen, grp), ()),
        worker_patch=lambda remap: None,
        worker_patch_batch=lambda remaps: patch_calls.append(
            [
                (r.victim_logical_page_id, r.logical_page_id, r.target_block_id)
                for r in remaps
            ]
        ),
        group_idx=0,
        resolve_page_keys=lambda: {},
        copy_staged_page=lambda key, block: None,
        compact_slot_copy=lambda slots, blocks: slot_copy_calls.append(
            (list(slots), list(blocks))
        ),
    )

    assert slot_copy_calls == [([0, 1, 2], [10, 13, 21])]
    assert patch_calls == [[(0, 1, 10), (4, 2, 13)], [(1, 2, 21)]]
    state_a = lru.debug_state("req-a", 0, "layer.0", 0)
    state_b = lru.debug_state("req-b", 0, "layer.0", 0)
    assert dict(state_a["logical_to_block"]) == {1: 10, 2: 13, 3: 12, 5: 14}
    assert dict(state_b["logical_to_block"]) == {0: 20, 2: 21, 3: 23}


def test_admit_plan_matches_python_reference_randomized():
    # One batched admit_plan call must equal the sequential
    # sync_row/touch/plan loop on the Python reference, including the
    # compact-slot arithmetic.
    rng = random.Random(20260815)
    for _ in range(60):
        num_requests = rng.randint(1, 5)
        context_pages = rng.randint(4, 24)
        request_ids = [f"req-{idx}" for idx in range(num_requests)]
        if num_requests > 1 and rng.random() < 0.3:
            request_ids[rng.randrange(num_requests)] = None
        block_rows = []
        next_block = 0
        for _ in range(num_requests):
            row = []
            for _ in range(context_pages):
                if rng.random() < 0.4:
                    row.append(next_block)
                    next_block += 1
                else:
                    row.append(-1)
            block_rows.append(row)
        selected = [
            sorted({rng.randrange(context_pages) for _ in range(rng.randint(0, 10))})
            for _ in range(num_requests)
        ]
        missed = [
            sorted({rng.randrange(context_pages) for _ in range(rng.randint(0, 6))})
            for _ in range(num_requests)
        ]
        generations = [rng.choice([0, 0, 1]) for _ in range(num_requests)]
        prompt_lens = [context_pages * 16] * num_requests
        access_steps = [rng.randint(1, 500) for _ in range(num_requests)]
        pinned = [
            sorted({rng.randrange(context_pages) for _ in range(rng.randint(0, 3))})
            for _ in range(num_requests)
        ]

        py_lru = WorkerKVLRU(protected_sink_pages=2)
        cpp_lru = CPP.WorkerLru(protected_sink_pages=2)
        results = cpp_lru.admit_plan(
            layer_name=LAYER_A,
            group_idx=0,
            request_ids=request_ids,
            request_generations=generations,
            prompt_lens=prompt_lens,
            access_steps=access_steps,
            block_rows=block_rows,
            selected_by_req=selected,
            miss_by_req=missed,
            tokens_per_page=16,
            pinned_by_req=pinned,
        )
        assert len(results) == num_requests

        bases = []
        running = 0
        for miss_list in missed:
            bases.append(running)
            running += len(miss_list)

        all_applied = []
        all_steps = []
        for req_idx in range(num_requests):
            request_id = request_ids[req_idx]
            result = results[req_idx]
            if request_id is None:
                assert result.remaps == [] and result.fallback == []
                continue
            kwargs = dict(
                request_id=request_id,
                request_generation=generations[req_idx],
                layer_name=LAYER_A,
                group_idx=0,
            )
            py_lru.sync_row(
                **kwargs,
                block_row=block_rows[req_idx],
                prompt_len=prompt_lens[req_idx],
                tokens_per_page=16,
                access_step=access_steps[req_idx],
            )
            py_lru.touch(
                **kwargs,
                logical_page_ids=selected[req_idx],
                access_step=access_steps[req_idx],
            )
            py_remaps, py_fallback = py_lru.plan(
                **kwargs,
                miss_page_ids=missed[req_idx],
                selected_page_ids=selected[req_idx],
                access_step=access_steps[req_idx],
                pinned_page_ids=pinned[req_idx],
            )
            assert (result.row_index, result.row_length) == (-1, 0)
            assert result.request_id == request_id
            assert result.access_step == access_steps[req_idx]
            assert [_remap_tuple(r) for r in result.remaps] == [
                _remap_tuple(r) for r in py_remaps
            ]
            assert list(result.fallback) == py_fallback
            for remap in result.remaps:
                position = missed[req_idx].index(remap.logical_page_id)
                assert remap.compact_slot == bases[req_idx] + position
            # Commit half deterministically on both sides.
            applied = list(result.remaps)[::2]
            all_applied.extend(applied)
            all_steps.extend([access_steps[req_idx]] * len(applied))
            py_lru.commit(list(py_remaps)[::2], access_step=access_steps[req_idx])
        cpp_lru.commit_batch(all_applied, all_steps)

        for req_idx, request_id in enumerate(request_ids):
            if request_id is None:
                continue
            assert _py_state_dump(
                py_lru, request_id, generations[req_idx], LAYER_A
            ) == _cpp_state_dump(cpp_lru, request_id, generations[req_idx], LAYER_A)


# (max_swaps, threshold_mode, threshold, evict_selected): the study's presets
# (fixed 1/4 pages, relative 1.5x with and without the cap, absolute >= 10)
# plus a no-selected-eviction variant.
_HOT_PRESETS = [
    (1, "none", 1.5, True),
    (4, "none", 1.5, True),
    (0, "relative", 1.5, True),
    (4, "relative", 1.5, True),
    (0, "absolute", 10.0, True),
    (2, "relative", 2.0, False),
]


def _hot_policy_kwargs(preset):
    max_swaps, mode, threshold, evict_selected = preset
    return dict(
        eviction_policy="hot",
        hot_decay=0.7,
        hot_max_swaps=max_swaps,
        hot_threshold_mode=mode,
        hot_threshold=threshold,
        hot_evict_selected=evict_selected,
    )


@pytest.mark.parametrize("preset", _HOT_PRESETS)
def test_cpp_hot_policy_matches_python_reference(preset):
    rng = random.Random(20261012 + _HOT_PRESETS.index(preset))
    policy = _hot_policy_kwargs(preset)
    py_lru = WorkerKVLRU(protected_sink_pages=2, **policy)
    cpp_lru = CPP.WorkerLru(protected_sink_pages=2, **policy)
    assert py_lru.wants_token_counts() and cpp_lru.wants_token_counts()

    context_pages = 64
    request_ids = ["req-a", "req-b"]
    rows: dict[tuple[str, str], list[int]] = {}
    steps: dict[tuple[str, str], int] = {}
    next_block = [0]
    swaps = 0

    def row_for(request_id, layer):
        key = (request_id, layer)
        if key not in rows:
            rows[key] = [
                next_block[0] + i if rng.random() < 0.4 else -1
                for i in range(context_pages)
            ]
            next_block[0] += context_pages
        return rows[key]

    for it in range(400):
        request_id = rng.choice(request_ids)
        layer = rng.choice([LAYER_A, LAYER_B])
        row = row_for(request_id, layer)
        key = (request_id, layer)
        # Mostly advance one step; sometimes re-plan the same step (which
        # must not count twice) or jump ahead (decayed past the table).
        roll = rng.random()
        if roll < 0.1 and key in steps:
            step = steps[key]
        elif roll < 0.15:
            step = steps.get(key, 0) + 300
        else:
            step = steps.get(key, 0) + 1
        steps[key] = step
        kwargs = dict(
            request_id=request_id,
            request_generation=0,
            layer_name=layer,
            group_idx=0,
        )
        for lru in (py_lru, cpp_lru):
            lru.sync_row(
                **kwargs,
                block_row=row,
                prompt_len=context_pages * 16,
                tokens_per_page=16,
                access_step=step,
            )
        # A clustered top-k: a hot band plus scattered single-token pages.
        band = rng.randrange(context_pages - 8)
        selected = sorted(
            set(range(band, band + 8))
            | {rng.randrange(context_pages + 4) for _ in range(rng.randint(0, 16))}
        )
        counts = [rng.randint(1, 16) if band <= p < band + 8 else 1 for p in selected]
        misses = [p for p in selected if p >= context_pages or row[p] < 0]
        if rng.random() < 0.2 and misses:
            misses.append(misses[0])
        pinned = (
            sorted({rng.randrange(context_pages) for _ in range(3)})
            if rng.random() < 0.2
            else []
        )
        for lru in (py_lru, cpp_lru):
            lru.touch(**kwargs, logical_page_ids=selected, access_step=step)
        py_remaps, py_fallback = py_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=pinned,
            selected_token_counts=counts,
        )
        cpp_remaps, cpp_fallback = cpp_lru.plan(
            **kwargs,
            miss_page_ids=misses,
            selected_page_ids=selected,
            access_step=step,
            pinned_page_ids=pinned,
            selected_token_counts=counts,
        )
        assert [_remap_tuple(r) for r in py_remaps] == [
            _remap_tuple(r) for r in cpp_remaps
        ], f"plan divergence at iteration {it}"
        assert py_fallback == list(cpp_fallback), f"fallback divergence at {it}"
        max_swaps, _, _, evict_selected = preset
        if max_swaps:
            assert len(py_remaps) <= max_swaps
        if not evict_selected:
            assert not any(r.victim_selected for r in py_remaps)
        swaps += len(py_remaps)

        applied = [i for i in range(len(py_remaps)) if rng.random() < 0.8]
        py_lru.commit([py_remaps[i] for i in applied], access_step=step)
        cpp_lru.commit([cpp_remaps[i] for i in applied], access_step=step)
        for i in applied:
            remap = py_remaps[i]
            row[remap.victim_logical_page_id] = -1
            row[remap.logical_page_id] = remap.target_block_id

        for req in request_ids:
            for name in (LAYER_A, LAYER_B):
                assert _py_state_dump(py_lru, req, 0, name) == _cpp_state_dump(
                    cpp_lru, req, 0, name
                ), f"state divergence at iteration {it}: {req}/{name}"
    assert swaps > 0


def test_cpp_hot_admit_plan_matches_sequential_plan():
    rng = random.Random(20261013)
    policy = _hot_policy_kwargs((4, "relative", 1.5, True))
    for _ in range(40):
        num_requests = rng.randint(1, 5)
        context_pages = rng.randint(8, 40)
        request_ids = [f"req-{idx}" for idx in range(num_requests)]
        block_rows = [
            [
                rng.randrange(10_000) if rng.random() < 0.4 else -1
                for _ in range(context_pages)
            ]
            for _ in range(num_requests)
        ]
        selected = [
            sorted({rng.randrange(context_pages) for _ in range(rng.randint(0, 16))})
            for _ in range(num_requests)
        ]
        counts = [[rng.randint(1, 9) for _ in sel] for sel in selected]
        missed = [
            [p for p in sel if block_rows[r][p] < 0] for r, sel in enumerate(selected)
        ]
        access_steps = [rng.randint(1, 500) for _ in range(num_requests)]
        prompt_lens = [context_pages * 16] * num_requests

        py_lru = WorkerKVLRU(protected_sink_pages=2, **policy)
        cpp_lru = CPP.WorkerLru(protected_sink_pages=2, **policy)
        results = cpp_lru.admit_plan(
            layer_name=LAYER_A,
            group_idx=0,
            request_ids=request_ids,
            request_generations=[0] * num_requests,
            prompt_lens=prompt_lens,
            access_steps=access_steps,
            block_rows=block_rows,
            selected_by_req=selected,
            miss_by_req=missed,
            tokens_per_page=16,
            selected_counts_by_req=counts,
        )
        bases = [sum(len(m) for m in missed[:r]) for r in range(num_requests)]
        for r, request_id in enumerate(request_ids):
            kwargs = dict(
                request_id=request_id,
                request_generation=0,
                layer_name=LAYER_A,
                group_idx=0,
            )
            py_lru.sync_row(
                **kwargs,
                block_row=block_rows[r],
                prompt_len=prompt_lens[r],
                tokens_per_page=16,
                access_step=access_steps[r],
            )
            py_lru.touch(
                **kwargs, logical_page_ids=selected[r], access_step=access_steps[r]
            )
            py_remaps, py_fallback = py_lru.plan(
                **kwargs,
                miss_page_ids=missed[r],
                selected_page_ids=selected[r],
                access_step=access_steps[r],
                selected_token_counts=counts[r],
            )
            assert [_remap_tuple(x) for x in results[r].remaps] == [
                _remap_tuple(x) for x in py_remaps
            ]
            assert list(results[r].fallback) == py_fallback
            for remap in results[r].remaps:
                position = missed[r].index(remap.logical_page_id)
                assert remap.compact_slot == bases[r] + position
            assert _py_state_dump(py_lru, request_id, 0, LAYER_A) == (
                _cpp_state_dump(cpp_lru, request_id, 0, LAYER_A)
            )


def _admit_partial(lru, admissible, *, counts=None):
    # Pages 0-4 resident, misses 5-7 staged; admissible flags whole pages.
    return lru.admit_plan(
        layer_name=LAYER_A,
        group_idx=0,
        request_ids=["r"],
        request_generations=[0],
        prompt_lens=[16 * 9],
        access_steps=[5],
        block_rows=[[10, 11, 12, 13, 14, -1, -1, -1, 18]],
        selected_by_req=[[5, 6, 7]],
        miss_by_req=[[5, 6, 7]],
        tokens_per_page=16,
        selected_counts_by_req=counts,
        admissible_by_req=admissible,
    )[0]


@pytest.mark.parametrize(
    "policy",
    [
        dict(),
        dict(
            eviction_policy="hot",
            hot_max_swaps=0,
            hot_threshold_mode="none",
        ),
    ],
)
def test_cpp_admit_plan_admits_only_whole_staged_pages(policy):
    counts = [[8, 4, 2]] if policy else None
    full = _admit_partial(
        CPP.WorkerLru(protected_sink_pages=0, **policy), None, counts=counts
    )
    assert sorted(r.logical_page_id for r in full.remaps) == [5, 6, 7]

    lru = CPP.WorkerLru(protected_sink_pages=0, **policy)
    result = _admit_partial(lru, [[1, 0, 1]], counts=counts)
    assert sorted(r.logical_page_id for r in result.remaps) == [5, 7]
    assert list(result.fallback) == [6]
    slots = {r.logical_page_id: r.compact_slot for r in result.remaps}
    assert slots == {5: 0, 7: 2}


def _whole_ordinal_slots(miss_by_req, admissible):
    """Reference token-addressed slots: the j-th whole page of the event's
    CSR order owns slot j; a partial page owns none."""
    slots, ordinal = {}, 0
    for request, (misses, flags) in enumerate(zip(miss_by_req, admissible)):
        for page, whole in zip(misses, flags):
            if whole:
                slots[(request, page)] = ordinal
                ordinal += 1
    return slots


@pytest.mark.parametrize("token_staging", [False, True])
def test_cpp_admit_plan_slots_whole_pages_by_ordinal(token_staging):
    """Token-addressed staging gives each whole page the slot of its ordinal
    among the event's whole pages; page addressing its compact position."""
    miss_by_req = [[5, 6, 7], [2, 3, 4]]
    admissible = [[1, 0, 1], [0, 1, 1]]
    lru = CPP.WorkerLru(
        protected_sink_pages=0,
        eviction_policy="hot",
        hot_max_swaps=4,
        hot_threshold_mode="none",
        token_staging=token_staging,
    )
    assert lru.token_staging is token_staging
    results = lru.admit_plan(
        layer_name=LAYER_A,
        group_idx=0,
        request_ids=["a", "b"],
        request_generations=[0, 0],
        prompt_lens=[16 * 9, 16 * 9],
        access_steps=[5, 5],
        block_rows=[
            [10, 11, 12, 13, 14, -1, -1, -1, 18],
            [20, 21, -1, -1, -1, 25, 26, 27, 28],
        ],
        selected_by_req=miss_by_req,
        miss_by_req=miss_by_req,
        tokens_per_page=16,
        selected_counts_by_req=[[8, 4, 2], [1, 6, 3]],
        admissible_by_req=admissible,
    )
    slots = {
        (request, remap.logical_page_id): remap.compact_slot
        for request, result in enumerate(results)
        for remap in result.remaps
    }
    assert set(slots) == {(0, 5), (0, 7), (1, 3), (1, 4)}
    if token_staging:
        assert slots == _whole_ordinal_slots(miss_by_req, admissible)
        assert slots == {(0, 5): 0, (0, 7): 1, (1, 3): 2, (1, 4): 3}
    else:
        assert slots == {(0, 5): 0, (0, 7): 2, (1, 3): 4, (1, 4): 5}


def test_cpp_token_staging_needs_the_whole_page_flags():
    lru = CPP.WorkerLru(protected_sink_pages=0, token_staging=True)
    with pytest.raises(RuntimeError, match="whole-page flags"):
        _admit_partial(lru, None)


def test_cpp_admit_plan_validates_admissible_shape():
    lru = CPP.WorkerLru(protected_sink_pages=0)
    with pytest.raises(RuntimeError, match="admissible_by_req must match"):
        _admit_partial(lru, [[1, 1]])
    with pytest.raises(RuntimeError, match="admissible_by_req must match"):
        _admit_partial(lru, [[1, 1, 1], []])


def test_cpp_hot_policy_validation():
    with pytest.raises(ValueError, match="eviction_policy"):
        CPP.WorkerLru(protected_sink_pages=0, eviction_policy="lfu")
    for bad in (
        dict(hot_decay=1.0),
        dict(hot_max_swaps=-1),
        dict(hot_threshold_mode="ratio"),
        dict(hot_threshold=0.5),
        dict(hot_threshold_mode="absolute", hot_threshold=0.0),
    ):
        with pytest.raises(ValueError):
            CPP.WorkerLru(protected_sink_pages=0, eviction_policy="hot", **bad)
    # LRU ignores hot parameters entirely.
    assert not CPP.WorkerLru(protected_sink_pages=0, hot_decay=5.0).wants_token_counts()
    lru = CPP.WorkerLru(protected_sink_pages=0, eviction_policy="hot")
    lru.sync_row(
        request_id="r",
        request_generation=0,
        layer_name=LAYER_A,
        group_idx=0,
        block_row=[1, -1, 3],
        prompt_len=48,
        tokens_per_page=16,
        access_step=1,
    )
    with pytest.raises(ValueError, match="selected_token_counts"):
        lru.plan(
            request_id="r",
            request_generation=0,
            layer_name=LAYER_A,
            group_idx=0,
            miss_page_ids=[1],
            selected_page_ids=[0, 1],
            access_step=1,
            selected_token_counts=[1],
        )
    with pytest.raises(RuntimeError, match="selected_counts_by_req"):
        lru.admit_plan(
            layer_name=LAYER_A,
            group_idx=0,
            request_ids=["r"],
            request_generations=[0],
            prompt_lens=[48],
            access_steps=[2],
            block_rows=[[1, -1, 3]],
            selected_by_req=[[0, 1]],
            miss_by_req=[[1]],
            tokens_per_page=16,
            selected_counts_by_req=[[1]],
        )


def test_admit_worker_pages_with_cpp_lru_dict_path():
    # The batched driver falls back to resolve_page_keys/copy_staged_page
    # when no compact_slot_copy is wired (host/NIXL staging path).
    from vllm.v1.unified_kv.worker_placement import admit_worker_pages

    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    lru = CPP.WorkerLru(protected_sink_pages=1)
    copies = []
    patch_calls = []
    resolve_calls = []

    admit_worker_pages(
        layer_name="layer.0",
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(64,),
        access_steps=(100,),
        page_ids=torch.tensor([[0, 3, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[-1, 1, -1, -1]], dtype=torch.int32),
        token_to_req=torch.tensor([0], dtype=torch.int32),
        is_valid=torch.tensor([1], dtype=torch.bool),
        tokens_per_page=16,
        worker_lru=lru,
        worker_row=lambda rid, gen, grp: rows.get((rid, gen, grp), ()),
        worker_patch=lambda remap: None,
        worker_patch_batch=lambda remaps: patch_calls.append(
            [
                (r.victim_logical_page_id, r.logical_page_id, r.target_block_id)
                for r in remaps
            ]
        ),
        group_idx=0,
        resolve_page_keys=lambda: resolve_calls.append(1) or {("req-a", 1): "key-a1"},
        copy_staged_page=lambda key, block: copies.append((key, block)),
        compact_slot_copy=None,
    )

    assert copies == [("key-a1", 12)]
    assert patch_calls == [[(2, 1, 12)]]
    assert len(resolve_calls) == 1
    state = lru.debug_state("req-a", 0, "layer.0", 0)
    assert dict(state["logical_to_block"]) == {0: 10, 1: 12, 3: 13}
    assert state["version"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_pipeline_drains_copies_patches_and_releases():
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)

    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    prepared = SimpleNamespace(staging_cache=staging)
    released = []
    provider = SimpleNamespace(release_after_host_sync=lambda p: released.append(p))
    patch_calls = []
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_cpu[1, :4] = torch.tensor([20, 21, -1, 23], dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 4, 0, 0], dtype=torch.int32)

    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=lambda remaps: patch_calls.append(
            [
                (r.victim_logical_page_id, r.logical_page_id, r.target_block_id)
                for r in remaps
            ]
        ),
        page_ids=torch.tensor([[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor(
            [[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32
        ).cuda(),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1, 1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=2,
        request_ids=("req-a", "req-b"),
        request_generations=(0, 0),
        prompt_lens=(96, 64),
        access_steps=(100, 50),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0, "req-b": 1},
        tokens_per_page=16,
    )
    assert pipeline.has_pending
    pipeline.signal_consumed(prepared)
    pipeline.drain(full=True)

    assert not pipeline.has_pending
    # One flat batch per layer; the runner's patch buckets per request.
    assert patch_calls == [[(0, 1, 10), (4, 2, 13), (1, 2, 21)]]
    assert released == [prepared]
    torch.accelerator.synchronize()
    assert torch.equal(persistent[10], staging[0])
    assert torch.equal(persistent[13], staging[1])
    assert torch.equal(persistent[21], staging[2])
    state_a = lru.debug_state("req-a", 0, "layer.0", 0)
    assert dict(state_a["logical_to_block"]) == {1: 10, 2: 13, 3: 12, 5: 14}

    # drain with nothing pending is a no-op
    pipeline.drain(full=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_pipeline_never_evicts_warm_pinned_pages():
    """Without conservation the producer frees a warm page's block at handoff,
    so the decode copy is the only one: admission must not pick it as victim."""
    from types import SimpleNamespace

    from vllm.v1.unified_kv.warm_pins import register_warm_pins, release_warm_pins
    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)
    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    prepared = SimpleNamespace(staging_cache=staging)
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    patch_calls: list[tuple[str, int]] = []
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_cpu[1, :4] = torch.tensor([20, 21, -1, 23], dtype=torch.int32)
    bt_row_lens = torch.tensor([6, 4, 0, 0], dtype=torch.int32)
    # Unpinned, req-a page 0 (block 10) is the first victim (see the test above).
    register_warm_pins("req-a", 0, {0: (0, 3, 4)})
    try:
        pipeline.submit(
            prepared=prepared,
            provider=provider,
            worker_patch=None,
            worker_patch_batch=lambda remaps: patch_calls.extend(
                (r.request_id, r.victim_logical_page_id) for r in remaps
            ),
            page_ids=torch.tensor(
                [[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32
            ).cuda(),
            remote_pages=torch.tensor(
                [[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32
            ).cuda(),
            token_to_req=torch.tensor([0, 1], dtype=torch.int32).cuda(),
            is_valid=torch.tensor([1, 1], dtype=torch.bool).cuda(),
            persistent_kv_cache=persistent,
            layer_name="layer.0",
            group_idx=0,
            num_requests=2,
            request_ids=("req-a", "req-b"),
            request_generations=(0, 0),
            prompt_lens=(96, 64),
            access_steps=(100, 50),
            block_table_cpu=bt_cpu,
            block_table_gpu=bt_cpu.clone().cuda(),
            block_table_row_lens=bt_row_lens,
            row_index_map={"req-a": 0, "req-b": 1},
            tokens_per_page=16,
        )
        pipeline.signal_consumed(prepared)
        pipeline.drain(full=True)
    finally:
        release_warm_pins("req-a")

    assert ("req-b", 1) in patch_calls
    assert all(victim not in (0, 3, 4) for rid, victim in patch_calls if rid == "req-a")
    torch.accelerator.synchronize()
    assert not persistent[10].any() and not persistent[13].any()
    state_a = lru.debug_state("req-a", 0, "layer.0", 0)
    assert {0: 10, 3: 12, 4: 13}.items() <= dict(state_a["logical_to_block"]).items()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_pipeline_reuses_step_requests_and_group_pins(monkeypatch):
    """Later layers of a step resubmit the cached request identity and pins."""
    from types import SimpleNamespace

    from vllm.v1.unified_kv import warm_pins
    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    monkeypatch.setattr(warm_pins, "_PINS", {})
    monkeypatch.setattr(warm_pins, "_BY_GROUP", {})
    monkeypatch.setattr(warm_pins, "_KEYS", {})
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)
    assert pipeline._keyed_submit
    worker = pipeline._worker
    calls: list[tuple[tuple, dict]] = []

    class Spy:
        def __getattr__(self, name):
            return getattr(worker, name)

        def submit(self, *args, **kwargs):
            calls.append((args, kwargs))
            return worker.submit(*args, **kwargs)

    pipeline._worker = Spy()
    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(64, 2, 584).cuda()
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    patch_calls: list[tuple[str, str, int]] = []
    bt_rows = {
        0: [[10, -1, -1, 12, 13, 14], [20, 21, -1, 23]],
        1: [[30, -1, -1, 32, 33, 34], [40, 41, -1, 43]],
    }
    request_ids = ("req-a", "req-b")
    generations = (0, 0)
    prompt_lens = (96, 64)
    access_steps = (100, 50)
    row_index_map = {"req-a": 0, "req-b": 1}
    for group in (0, 1):
        warm_pins.register_warm_pins("req-a", 0, {group: (0, 3, 4)})
    for group, layer in ((0, "layer.0"), (1, "layer.1")):
        bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
        bt_cpu[0, :6] = torch.tensor(bt_rows[group][0], dtype=torch.int32)
        bt_cpu[1, :4] = torch.tensor(bt_rows[group][1], dtype=torch.int32)
        prepared = SimpleNamespace(staging_cache=staging)
        pipeline.submit(
            prepared=prepared,
            provider=provider,
            worker_patch=None,
            worker_patch_batch=lambda remaps, layer=layer: patch_calls.extend(
                (layer, r.request_id, r.victim_logical_page_id) for r in remaps
            ),
            page_ids=torch.tensor(
                [[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32
            ).cuda(),
            remote_pages=torch.tensor(
                [[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32
            ).cuda(),
            token_to_req=torch.tensor([0, 1], dtype=torch.int32).cuda(),
            is_valid=torch.tensor([1, 1], dtype=torch.bool).cuda(),
            persistent_kv_cache=persistent,
            layer_name=layer,
            group_idx=group,
            num_requests=2,
            request_ids=request_ids,
            request_generations=generations,
            prompt_lens=prompt_lens,
            access_steps=access_steps,
            block_table_cpu=bt_cpu,
            block_table_gpu=bt_cpu.clone().cuda(),
            block_table_row_lens=torch.tensor([6, 4, 0, 0], dtype=torch.int32),
            row_index_map=row_index_map,
            tokens_per_page=16,
        )
        pipeline.signal_consumed(prepared)
        pipeline.drain(full=True)

    (first_args, first_kwargs), (second_args, second_kwargs) = calls
    assert first_args[9] == ["req-a", "req-b"] and second_args[9] == []
    assert first_args[20] is row_index_map and second_args[20] is None
    assert first_kwargs["request_key"] == second_kwargs["request_key"]
    # Each group's first submit ships its pins under a fresh key.
    assert first_kwargs["pins_key"] != second_kwargs["pins_key"]
    assert "pinned_by_req" in second_kwargs
    for layer in ("layer.0", "layer.1"):
        assert (layer, "req-b", 1) in patch_calls
        assert all(
            victim not in (0, 3, 4)
            for name, rid, victim in patch_calls
            if name == layer and rid == "req-a"
        )

    with pytest.raises(RuntimeError, match="pins_key"):
        worker.submit(
            99,
            *second_args[1:9],
            ["req-a", "req-b"],
            [0, 0],
            [96, 64],
            [100, 50],
            *second_args[13:20],
            row_index_map,
            *second_args[21:],
            pins_key=10**9,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_pipeline_patches_block_tables_on_worker_thread():
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)

    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    prepared = SimpleNamespace(staging_cache=staging)
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_cpu[1, :4] = torch.tensor([20, 21, -1, 23], dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 4, 0, 0], dtype=torch.int32)
    mirror_requests = {
        "req-a": SimpleNamespace(block_ids=[[10, -1, -1, 12, 13, 14]]),
        "req-b": SimpleNamespace(block_ids=[[20, 21, -1, 23]]),
    }

    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=None,
        page_ids=torch.tensor([[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor(
            [[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32
        ).cuda(),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1, 1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=2,
        request_ids=("req-a", "req-b"),
        request_generations=(0, 0),
        prompt_lens=(96, 64),
        access_steps=(100, 50),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0, "req-b": 1},
        mirror_requests=mirror_requests,
        tokens_per_page=16,
    )
    assert pipeline.has_pending
    pipeline.signal_consumed(prepared)
    pipeline.drain(full=True)
    assert not pipeline.has_pending

    torch.accelerator.synchronize()
    # Victim columns go remote; incoming columns point at the target blocks;
    # untouched columns keep their loaded row content.
    assert bt_cpu[0].tolist() == [-1, 10, 13, 12, -1, 14]
    assert bt_cpu[1].tolist() == [20, -1, 21, 23, 0, 0]
    assert torch.equal(bt_gpu[0].cpu(), bt_cpu[0])
    assert torch.equal(bt_gpu[1].cpu(), bt_cpu[1])
    # Untouched rows stay zero.
    assert bt_cpu[2:].sum() == 0

    # The Python block-id mirror is patched on THIS thread, not on the worker:
    # mutating it needs the GIL, which a worker would have to hold for the
    # whole pybind loop (blocking the main thread and serializing workers
    # against each other). The worker stages the remaps; the step-boundary
    # replay applies them. Until then the mirror legitimately lags.
    if not pipeline._worker.mirror_replay_active:
        # Default since the departing-request snapshot landed: nobody reads the
        # mirror while the request is in the batch, so it is not maintained
        # per step at all. gpu_model_runner._snapshot_unified_kv_block_ids
        # refreshes it from the live row when the request leaves.
        assert mirror_requests["req-a"].block_ids[0] == [10, -1, -1, 12, 13, 14]
        assert mirror_requests["req-b"].block_ids[0] == [20, 21, -1, 23]
        assert pipeline.replay_mirror_patches() == 0
        return
    if pipeline._worker.mirror_replay_deferred:
        # Staged, not yet applied: the mirror still holds the loaded row.
        assert mirror_requests["req-a"].block_ids[0] == [10, -1, -1, 12, 13, 14]
        assert pipeline.replay_mirror_patches() == 3
    assert mirror_requests["req-a"].block_ids[0] == [-1, 10, 13, 12, -1, 14]
    assert mirror_requests["req-b"].block_ids[0] == [20, -1, 21, 23]
    # Replaying again must not double-apply.
    assert pipeline.replay_mirror_patches() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_pipeline_discard_unblocks_worker_without_patching():
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)
    staging = torch.zeros(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    prepared = SimpleNamespace(staging_cache=staging)
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    patch_calls = []
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 0, 0, 0], dtype=torch.int32)

    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=lambda remaps: patch_calls.append(list(remaps)),
        page_ids=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        token_to_req=torch.tensor([0], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(96,),
        access_steps=(100,),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0},
        tokens_per_page=16,
    )
    # Fault path: no signal_consumed, discard must still unblock the worker.
    pipeline.discard()
    assert not pipeline.has_pending
    assert patch_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mark_layer", ["layer.0", "layer.9", None])
def test_early_inputs_ready_mark_is_layer_scoped(mark_layer):
    """A mark is adopted only by the layer that made it.

    The grouping D2H reads what miss detection just wrote, so its ordering edge
    belongs right after detect rather than in submit (which runs behind the
    peer-fetch publish kernels). Adopting *another* layer's mark would be worse
    than not marking at all: that edge predates this layer's detect, so the
    copies could read the tensor while the kernel is still writing it. The
    counters are the only direct evidence — the phase timing is dominated by
    GPU lag and moves the same either way.
    """
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
    worker = pipeline._worker
    staging = torch.zeros(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    prepared = SimpleNamespace(staging_cache=staging)
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 0, 0, 0], dtype=torch.int32)

    if mark_layer is not None:
        pipeline.mark_inputs_ready(mark_layer)
    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=lambda remaps: None,
        page_ids=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        token_to_req=torch.tensor([0], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(96,),
        access_steps=(100,),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0},
        tokens_per_page=16,
    )
    pipeline.signal_consumed(prepared)
    pipeline.drain(full=True)

    claimed = 1 if mark_layer == "layer.0" else 0
    assert worker.marks_claimed == claimed
    assert worker.marks_self_recorded == 1 - claimed


def test_admit_plan_validates_pin_ordinals_and_preserves_defaults():
    args = dict(
        layer_name=LAYER_A,
        group_idx=0,
        request_ids=["req-a", None],
        request_generations=None,
        prompt_lens=None,
        access_steps=[10, 20],
        block_rows=[[10, -1, 12, 13], []],
        selected_by_req=[[1, 3], []],
        miss_by_req=[[1], [2]],
        tokens_per_page=16,
    )
    lru = CPP.WorkerLru(protected_sink_pages=0)
    with pytest.raises(RuntimeError, match="pinned_by_req.*length"):
        lru.admit_plan(**args, pinned_by_req=[[]])
    assert lru.num_states() == 0
    unpinned = lru.admit_plan(**args)[0]
    assert unpinned.remaps
    pinned = CPP.WorkerLru(protected_sink_pages=0).admit_plan(
        **args, pinned_by_req=[[0, 2], []]
    )[0]
    assert not pinned.remaps
    assert pinned.fallback == [1]
    assert (pinned.row_index, pinned.row_length) == (-1, 0)
    with pytest.raises(AttributeError):
        pinned.row_index = 1


def _native_plan_inputs(dtype=torch.int32):
    # Both row stride and the valid-length stride differ from contiguous
    # storage. The unreferenced row and every suffix contain poison values.
    storage = torch.full((6, 12), 901, dtype=torch.int32)
    table = storage[::2, :8]
    table[0] = torch.tensor([20, 21, -1, 23, 24, -1, 26, 27])
    table[2, :7] = torch.tensor([10, -1, -1, 12, 13, 14, -1])
    lengths = torch.tensor([8, 902, 0, 902, 7, 902], dtype=torch.int32)[::2]
    return dict(
        page_ids=torch.tensor(
            [[1, 2, 5, -1], [3, 4, -1, -1], [0, 2, 7, -1], [4, 5, 6, 7]],
            dtype=dtype,
            device="cuda",
        ),
        remote_pages=torch.tensor(
            [[1, 2, 6, 7], [3, 4, -1, -1], [2, 5, 8, -1], [0, 3, 4, 5]],
            dtype=dtype,
            device="cuda",
        ),
        token_to_req=torch.tensor([0, 1, 2, 0], dtype=dtype, device="cuda"),
        is_valid=torch.tensor([True, True, True, False], device="cuda"),
        layer_name=LAYER_A,
        group_idx=0,
        request_ids=["req-a", None, "req-b"],
        request_generations=[3, 99, 7],
        prompt_lens=[112, 16, 128],
        access_steps=[100, 50, 70],
        tokens_per_page=16,
        num_requests=3,
        staging_partition=1,
        block_table_cpu=table,
        block_table_row_lens=lengths,
        row_index_map={"req-a": 2, "req-b": 0},
        pinned_by_req=[[2, 4], [], [1, 5]],
    )


def _sync_native_plan(lru, inputs):
    selected, missed = _torch_reference_group(
        inputs["page_ids"],
        inputs["remote_pages"],
        inputs["token_to_req"],
        inputs["is_valid"],
        inputs["num_requests"],
    )
    rows = []
    for rid in inputs["request_ids"]:
        if rid is None:
            rows.append([])
            continue
        idx = inputs["row_index_map"][rid]
        length = int(inputs["block_table_row_lens"][idx])
        rows.append(inputs["block_table_cpu"][idx, :length].tolist())
    return lru.admit_plan(
        layer_name=inputs["layer_name"],
        group_idx=inputs["group_idx"],
        request_ids=inputs["request_ids"],
        request_generations=inputs["request_generations"],
        prompt_lens=inputs["prompt_lens"],
        access_steps=inputs["access_steps"],
        block_rows=rows,
        selected_by_req=selected,
        miss_by_req=missed,
        tokens_per_page=inputs["tokens_per_page"],
        pinned_by_req=inputs["pinned_by_req"],
    )


def _native_plan_dump(results):
    return [
        (
            item.request_id,
            item.request_generation,
            item.access_step,
            [(_remap_tuple(remap), remap.compact_slot) for remap in item.remaps],
            list(item.fallback),
        )
        for item in results
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device_grouping", [False, True, "packed"])
@pytest.mark.parametrize(
    "dtype,valid_dtype",
    [(torch.int32, torch.bool), (torch.int64, torch.bool), (torch.int32, torch.int32)],
)
def test_native_plan_matches_sync_and_reuses_inputs(
    device_grouping, dtype, valid_dtype
):
    group_addr = packed_addr = 0
    if device_grouping:
        ext = _peer_fetch_ext()
        if ext is None:
            pytest.skip("device grouping extension unavailable")
        group_addr = ext.group_pages_waiter_address()
        assert group_addr
        if device_grouping == "packed":
            if not hasattr(ext, "group_pages_packed_waiter_address"):
                pytest.skip("packed device grouping unavailable")
            packed_addr = ext.group_pages_packed_waiter_address()
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(
        lru, 0, group_addr, group_pages_packed_addr=packed_addr
    )
    inputs = _native_plan_inputs(dtype)
    inputs["is_valid"] = inputs["is_valid"].to(valid_dtype)
    payload = torch.arange(32 * 2 * 584, device="cuda").reshape(32, 2, 584)
    gpu_table = inputs["block_table_cpu"].cuda()
    payload_before = payload.clone()
    gpu_before = gpu_table.clone()
    cpu_before = inputs["block_table_cpu"].clone()
    rng = random.Random(20260914)
    namespaces = set()
    saw_remap = saw_fallback = False
    try:
        # More than four calls exercise the peer-fetch grouping buffer ring.
        # Reuse the exact tensor allocations, only after consuming each plan.
        for step in range(12):
            inputs["layer_name"] = [LAYER_A, LAYER_B][step % 2]
            inputs["request_generations"] = [step // 4, 99, step // 6]
            inputs["access_steps"] = [100 + step, 50 + step, 70 + step]
            inputs["staging_partition"] = step % 2
            if step:
                page_values = [[rng.randrange(10) for _ in range(4)] for _ in range(4)]
                miss_values = [[rng.randrange(10) for _ in range(4)] for _ in range(4)]
                inputs["page_ids"].copy_(torch.tensor(page_values, dtype=dtype))
                inputs["remote_pages"].copy_(torch.tensor(miss_values, dtype=dtype))
            expected = _sync_native_plan(oracle, inputs)
            detection_before = {
                name: inputs[name].clone()
                for name in ("page_ids", "remote_pages", "token_to_req", "is_valid")
            }
            worker.pause_plans_for_test(True)
            worker.submit_plan(step + 1, **inputs)
            worker.wait_plan_started_for_test(step + 1)
            assert worker.plan_completed_count == step
            assert torch.equal(inputs["block_table_cpu"], cpu_before)
            assert torch.equal(gpu_table, gpu_before)
            assert torch.equal(payload, payload_before)
            worker.pause_plans_for_test(False)
            # There is deliberately no signal_consumed on a plan-only task.
            actual = worker.wait_plan(step + 1)
            assert _native_plan_dump(actual) == _native_plan_dump(expected)
            assert [(r.row_index, r.row_length) for r in actual] == [
                (2, 7),
                (-1, 0),
                (0, 8),
            ]
            assert not worker.has_plan(step + 1)
            assert worker.plan_completed_count == step + 1
            saw_remap |= any(r.remaps for r in actual)
            saw_fallback |= any(r.fallback for r in actual)
            for i, rid in enumerate(inputs["request_ids"]):
                if rid is not None:
                    namespaces.add(
                        (rid, inputs["request_generations"][i], inputs["layer_name"])
                    )
            for rid, generation, layer in namespaces:
                assert lru.debug_state(rid, generation, layer, 0) == oracle.debug_state(
                    rid, generation, layer, 0
                )
                assert lru.debug_state(rid, generation, layer, 0)["version"] == 0
            assert torch.equal(inputs["block_table_cpu"], cpu_before)
            assert torch.equal(gpu_table, gpu_before)
            assert torch.equal(payload, payload_before)
            for name, before in detection_before.items():
                assert torch.equal(inputs[name], before)
        assert saw_remap and saw_fallback
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "grouping", ["host", "device", "device_without_counts", "device_packed"]
)
def test_native_hot_plan_receives_token_counts(grouping):
    group_addr = counts_addr = packed_addr = 0
    if grouping != "host":
        ext = _peer_fetch_ext()
        if ext is None or not hasattr(ext, "group_pages_counts_waiter_address"):
            pytest.skip("device grouping with counts unavailable")
        group_addr = ext.group_pages_waiter_address()
        if grouping in ("device", "device_packed"):
            counts_addr = ext.group_pages_counts_waiter_address()
        if grouping == "device_packed":
            if not hasattr(ext, "group_pages_packed_waiter_address"):
                pytest.skip("packed device grouping unavailable")
            packed_addr = ext.group_pages_packed_waiter_address()
    torch.accelerator.set_device_index(0)
    policy = _hot_policy_kwargs((0, "none", 1.5, True))
    lru = CPP.WorkerLru(protected_sink_pages=0, **policy)
    oracle = CPP.WorkerLru(protected_sink_pages=0, **policy)
    worker = CPP.AdmissionWorker(
        lru, 0, group_addr, counts_addr, group_pages_packed_addr=packed_addr
    )
    inputs = _native_plan_inputs()
    inputs["page_ids"] = torch.zeros(4, 16, dtype=torch.int32, device="cuda")
    inputs["remote_pages"] = torch.zeros(4, 16, dtype=torch.int32, device="cuda")
    rng = random.Random(20261015)
    saw_remap = False
    try:
        for step in range(8):
            inputs["access_steps"] = [100 + step, 50 + step, 70 + step]
            inputs["staging_partition"] = step % 2
            # Skewed selections so token counts differ from page counts.
            pages = [
                [rng.choice([0, 1, 1, 3, 3, 3, 5, 6, 8]) for _ in range(16)]
                for _ in range(4)
            ]
            inputs["page_ids"].copy_(torch.tensor(pages, dtype=torch.int32))
            inputs["remote_pages"].copy_(inputs["page_ids"])
            num_tokens = inputs["token_to_req"].shape[0]
            keep = inputs["is_valid"] & (inputs["token_to_req"] >= 0)
            counts: list[list[int]] = []
            selected = _unique_pages_by_request(
                inputs["page_ids"].reshape(num_tokens, -1),
                inputs["token_to_req"].to(torch.int64),
                keep,
                inputs["num_requests"],
                counts,
            )
            _, missed = _torch_reference_group(
                inputs["page_ids"],
                inputs["remote_pages"],
                inputs["token_to_req"],
                inputs["is_valid"],
                inputs["num_requests"],
            )
            rows = []
            for rid in inputs["request_ids"]:
                if rid is None:
                    rows.append([])
                    continue
                idx = inputs["row_index_map"][rid]
                length = int(inputs["block_table_row_lens"][idx])
                rows.append(inputs["block_table_cpu"][idx, :length].tolist())
            expected = oracle.admit_plan(
                layer_name=inputs["layer_name"],
                group_idx=0,
                request_ids=inputs["request_ids"],
                request_generations=inputs["request_generations"],
                prompt_lens=inputs["prompt_lens"],
                access_steps=inputs["access_steps"],
                block_rows=rows,
                selected_by_req=selected,
                miss_by_req=missed,
                tokens_per_page=16,
                pinned_by_req=inputs["pinned_by_req"],
                selected_counts_by_req=counts,
            )
            worker.submit_plan(step + 1, **inputs)
            actual = worker.wait_plan(step + 1)
            assert _native_plan_dump(actual) == _native_plan_dump(expected)
            saw_remap |= any(r.remaps for r in actual)
            for i, rid in enumerate(inputs["request_ids"]):
                if rid is None:
                    continue
                generation = inputs["request_generations"][i]
                state = lru.debug_state(rid, generation, LAYER_A, 0)
                assert state == oracle.debug_state(rid, generation, LAYER_A, 0)
                assert any(heat > 1.0 for heat in state["heat"].values())
        assert saw_remap
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_plan_noncontiguous_validity_preserves_mask():
    ext = _peer_fetch_ext()
    if ext is None:
        pytest.skip("device grouping extension unavailable")
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru, 0, ext.group_pages_waiter_address())
    inputs = _native_plan_inputs()
    backing = torch.ones(8, dtype=torch.bool, device="cuda")
    backing[::2].copy_(inputs["is_valid"])
    inputs["is_valid"] = backing[::2]
    assert not inputs["is_valid"].is_contiguous()
    expected = _sync_native_plan(oracle, inputs)
    try:
        worker.submit_plan(1, **inputs)
        assert _native_plan_dump(worker.wait_plan(1)) == _native_plan_dump(expected)
        for rid, gen in [("req-a", 3), ("req-b", 7)]:
            assert lru.debug_state(rid, gen, LAYER_A, 0) == oracle.debug_state(
                rid, gen, LAYER_A, 0
            )
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_plan_submit_snapshots_rows_metadata_and_pins():
    import threading

    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru)
    inputs = _native_plan_inputs()
    expected = _sync_native_plan(oracle, inputs)
    worker.pause_plans_for_test(True)
    try:
        worker.submit_plan(1, **inputs)
        worker.wait_plan_started_for_test(1)
        assert worker.has_plan(1)
        assert worker.plan_completed_count == 0
        assert worker.plan_worker_tid not in (0, threading.get_native_id())
        assert lru.num_states() == 0
        inputs["block_table_cpu"].fill_(777)
        inputs["block_table_row_lens"].zero_()
        inputs["row_index_map"].clear()
        inputs["request_generations"][:] = [999] * 3
        inputs["access_steps"][:] = [999] * 3
        inputs["prompt_lens"][:] = [0] * 3
        inputs["pinned_by_req"][0][:] = [0, 1, 2, 3, 4, 5, 6]
        inputs["pinned_by_req"][2].clear()
        worker.pause_plans_for_test(False)
        actual = worker.wait_plan(1)
        assert _native_plan_dump(actual) == _native_plan_dump(expected)
        assert [(r.row_index, r.row_length) for r in actual] == [
            (2, 7),
            (-1, 0),
            (0, 8),
        ]
        assert actual[2].remaps[0].compact_slot == 6
        assert torch.all(inputs["block_table_cpu"] == 777)
        assert torch.all(inputs["block_table_row_lens"] == 0)
        for rid, generation in [("req-a", 3), ("req-b", 7)]:
            assert lru.debug_state(rid, generation, LAYER_A, 0) == oracle.debug_state(
                rid, generation, LAYER_A, 0
            )
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mark_layer", [LAYER_A, LAYER_B, None])
def test_native_plan_early_mark_is_layer_scoped(mark_layer):
    torch.accelerator.set_device_index(0)
    worker = CPP.AdmissionWorker(CPP.WorkerLru(protected_sink_pages=0))
    inputs = _native_plan_inputs()
    try:
        if mark_layer is not None:
            worker.mark_inputs_ready(mark_layer)
        else:
            inputs["request_generations"] = None
            inputs["prompt_lens"] = None
            inputs["pinned_by_req"] = None
        worker.submit_plan(1, **inputs)
        assert worker.wait_plan(1)[0].remaps
        claimed = int(mark_layer == LAYER_A)
        assert worker.marks_claimed == claimed
        assert worker.marks_self_recorded == 1 - claimed
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_plan_discard_does_not_commit_or_repeat_recency():
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru)
    inputs = _native_plan_inputs()
    try:
        expected = _sync_native_plan(oracle, inputs)
        assert any(r.remaps for r in expected)
        worker.submit_plan(1, **inputs)
        worker.discard_plan(1)
        assert not worker.has_plan(1)
        for rid, gen in [("req-a", 3), ("req-b", 7)]:
            assert lru.debug_state(rid, gen, LAYER_A, 0) == oracle.debug_state(
                rid, gen, LAYER_A, 0
            )
        with pytest.raises(RuntimeError, match="unknown or consumed"):
            worker.discard_plan(1)
        inputs["access_steps"] = [101, 51, 71]
        expected = _sync_native_plan(oracle, inputs)
        worker.submit_plan(2, **inputs)
        assert _native_plan_dump(worker.wait_plan(2)) == _native_plan_dump(expected)
        for rid, gen in [("req-a", 3), ("req-b", 7)]:
            assert lru.debug_state(rid, gen, LAYER_A, 0) == oracle.debug_state(
                rid, gen, LAYER_A, 0
            )
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_plan_tags_and_retired_errors_are_consumed_once():
    torch.accelerator.set_device_index(0)
    worker = CPP.AdmissionWorker(CPP.WorkerLru(protected_sink_pages=0))
    inputs = _native_plan_inputs()
    try:
        for method in (
            worker.wait_plan,
            worker.discard_plan,
            worker.wait_plan_started_for_test,
        ):
            with pytest.raises(RuntimeError, match="unknown or consumed"):
                method(999)
        worker.submit_plan(10, **inputs)
        with pytest.raises(RuntimeError, match="monotonically"):
            worker.submit_plan(10, **inputs)
        worker.wait_plan(10)
        with pytest.raises(RuntimeError, match="unknown or consumed"):
            worker.wait_plan(10)
        with pytest.raises(RuntimeError, match="monotonically"):
            worker.submit_plan(9, **inputs)
        # This fails in the backend after grouping/D2H has retired, without a
        # device trap or any callback from the native thread into Python.
        inputs["tokens_per_page"] = 0
        worker.submit_plan(11, **inputs)
        with pytest.raises(ValueError, match="tokens_per_page must be positive"):
            worker.wait_plan(11)
        assert not worker.has_plan(11)
        with pytest.raises(RuntimeError, match="unknown or consumed"):
            worker.discard_plan(11)
        worker.submit_plan(12, **inputs)
        # Cleanup consumes the retired planning failure without replacing the
        # original attention/fetch error that caused the caller to discard.
        worker.discard_plan(12)
        assert not worker.has_plan(12)
        inputs["tokens_per_page"] = 16
        worker.submit_plan(13, **inputs)
        assert worker.wait_plan(13)[0].remaps
        assert worker.plan_completed_count == 2
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "bad_field",
    [
        "request_ids",
        "duplicate_namespace",
        "request_generations",
        "prompt_lens",
        "access_steps",
        "pinned_by_req",
        "table_dtype",
        "table_device",
        "table_dim",
        "table_stride",
        "length_dtype",
        "length_dim",
        "length_count",
        "length_range",
        "row_missing",
        "row_range",
        "input_device",
        "input_shape",
    ],
)
def test_native_plan_submit_validation_is_atomic(bad_field):
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru)
    inputs = _native_plan_inputs()
    bad = dict(inputs)
    if bad_field in {
        "request_ids",
        "request_generations",
        "prompt_lens",
        "access_steps",
        "pinned_by_req",
    }:
        bad[bad_field] = []
    elif bad_field == "duplicate_namespace":
        bad["request_ids"] = ["req-a", None, "req-a"]
        bad["request_generations"] = [3, 99, 3]
    elif bad_field == "table_dtype":
        bad["block_table_cpu"] = inputs["block_table_cpu"].long()
    elif bad_field == "table_device":
        bad["block_table_cpu"] = inputs["block_table_cpu"].cuda()
    elif bad_field == "table_dim":
        bad["block_table_cpu"] = inputs["block_table_cpu"].reshape(-1)
    elif bad_field == "table_stride":
        bad["block_table_cpu"] = inputs["block_table_cpu"][:, ::2]
    elif bad_field == "length_dtype":
        bad["block_table_row_lens"] = inputs["block_table_row_lens"].long()
    elif bad_field == "length_dim":
        bad["block_table_row_lens"] = inputs["block_table_row_lens"].unsqueeze(0)
    elif bad_field == "length_count":
        bad["block_table_row_lens"] = inputs["block_table_row_lens"][:1]
    elif bad_field == "length_range":
        bad["block_table_row_lens"] = torch.tensor([9, 0, 7], dtype=torch.int32)
    elif bad_field == "row_missing":
        bad["row_index_map"] = {}
    elif bad_field == "row_range":
        bad["row_index_map"] = {"req-a": -1, "req-b": 0}
    elif bad_field == "input_device":
        bad["remote_pages"] = inputs["remote_pages"].cpu()
    elif bad_field == "input_shape":
        bad["remote_pages"] = inputs["remote_pages"][:, :1]
    try:
        with pytest.raises(RuntimeError):
            worker.submit_plan(1, **bad)
        assert not worker.has_plan(1)
        assert lru.num_states() == 0
        # Rejection did not enqueue work or reserve the tag.
        worker.submit_plan(1, **inputs)
        assert worker.wait_plan(1)[0].remaps
    finally:
        worker.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit_shutdown", [False, True])
def test_native_plan_shutdown_retires_paused_and_queued_inputs(explicit_shutdown):
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru)
    inputs = _native_plan_inputs()
    worker.pause_plans_for_test(True)
    worker.submit_plan(1, **inputs)
    worker.wait_plan_started_for_test(1)
    worker.submit_plan(2, **inputs)
    if explicit_shutdown:
        worker.shutdown()
        assert lru.num_states() == 0
        assert worker.plan_completed_count == 0
        for tag in (1, 2):
            assert worker.has_plan(tag)
            with pytest.raises(RuntimeError, match="worker stopped"):
                worker.wait_plan(tag)
            assert not worker.has_plan(tag)
        with pytest.raises(RuntimeError, match="worker stopped"):
            worker.submit_plan(3, **inputs)
        worker.shutdown()
    else:
        # The destructor must release the GIL while waking and joining lanes.
        del worker
        assert lru.num_states() == 0


def _admission_thread_affinity():
    """Cpus_allowed_list of the 'ukv-admission' thread of this process."""
    import os

    for tid in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{tid}/comm") as fh:
                if fh.read().strip() != "ukv-admission":
                    continue
            with open(f"/proc/self/task/{tid}/status") as fh:
                for line in fh:
                    if line.startswith("Cpus_allowed_list:"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            continue
    return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_worker_pins_to_one_cpu(monkeypatch):
    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    monkeypatch.delenv("UNIFIED_KV_ADMISSION_CORE", raising=False)
    torch.accelerator.set_device_index(0)
    _pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
    for _ in range(100):
        affinity = _admission_thread_affinity()
        if affinity is not None:
            break
        time.sleep(0.05)
    assert affinity is not None, "ukv-admission thread did not start"
    assert "," not in affinity and "-" not in affinity, (
        f"expected a single pinned core, got {affinity}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_worker_affinity_can_be_disabled(monkeypatch):
    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    monkeypatch.setenv("UNIFIED_KV_ADMISSION_CORE", "off")
    torch.accelerator.set_device_index(0)
    _pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
    for _ in range(100):
        affinity = _admission_thread_affinity()
        if affinity is not None:
            break
        time.sleep(0.05)
    assert affinity is not None, "ukv-admission thread did not start"
    assert "," in affinity or "-" in affinity, (
        f"expected the full allowed set, got {affinity}"
    )


def test_admission_pin_core_respects_topology():
    from vllm.v1.unified_kv.worker_placement import (
        _admission_pin_cores,
        _parse_cpulist,
        _read_cpulist,
    )

    assert _parse_cpulist("0-3,8,10-12\n") == {0, 1, 2, 3, 8, 10, 11, 12}

    from vllm.v1.unified_kv.worker_placement import _current_cpu

    main_cpu = _current_cpu()
    allowed = os.sched_getaffinity(0)
    cores = _admission_pin_cores()
    if not cores:
        # Only legitimate on a single-cpu allowance or non-Linux.
        assert len(allowed) < 2 or not sys.platform.startswith("linux")
        return
    (core,) = cores
    assert core in allowed

    # Never a SMT sibling of the main thread's current core.
    siblings = _read_cpulist(
        f"/sys/devices/system/cpu/cpu{main_cpu}/topology/thread_siblings_list"
    )
    if siblings:
        assert core not in siblings

    # Same NUMA node as the main thread when topology is exposed.
    for node_dir in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        node_cpus = _read_cpulist(node_dir / "cpulist")
        if node_cpus and main_cpu in node_cpus:
            if node_cpus & allowed - siblings:
                assert core in node_cpus
            break

    # Deterministic per process.
    assert _admission_pin_cores() == cores


def _peer_fetch_ext():
    """The peer-fetch extension, or None when it is not built."""
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker,
        )

        return unified_kv_mps_worker.load_extension()
    except Exception:
        return None


class _FakeControlBlock:
    """Device FetchControl the test drives in place of the peer producer.

    The real block is IPC-shared and written by the producer's persistent
    kernel; backing it with a tensor here lets the test release
    ``completion_seq`` itself, which is exactly the edge the admission worker
    now waits on. Field order matches ``struct FetchControl``:
    request_ready, completion_seq, fault_code, fault_detail.
    """

    def __init__(self, device):
        # alignas(128); allocate the whole block so nothing aliases past it.
        self._words = torch.zeros(32, dtype=torch.int32, device=device)

    @property
    def control_ptr(self) -> int:
        return int(self._words.data_ptr())

    def release(self, fetch_seq: int) -> None:
        """Publish completion_seq = fetch_seq, as the producer would.

        Two properties matter, and both are needed to avoid deadlocking
        against the very spin under test. The write is a DMA rather than a
        ``fill_`` kernel, because a launch issued while a spin is in flight
        can be held until that spin exits on this platform (see
        ``_warm_publish_flag_scheduling``). And it is *async on a
        non-blocking stream*, because a plain ``cudaMemcpy`` carries legacy
        null-stream semantics and would serialize behind the worker's stream.
        The real producer is a resident kernel in the peer process, so it
        needs neither a launch slot nor a stream of ours.
        """
        source = torch.tensor([int(fetch_seq)], dtype=torch.int32).pin_memory()
        stream = torch.cuda.Stream()
        cudart = ctypes.CDLL("libcudart.so")
        # completion_seq is the second int32 of struct FetchControl.
        status = cudart.cudaMemcpyAsync(
            ctypes.c_void_p(int(self._words.data_ptr()) + 4),
            ctypes.c_void_p(int(source.data_ptr())),
            ctypes.c_size_t(4),
            ctypes.c_int(1),  # cudaMemcpyHostToDevice
            ctypes.c_void_p(stream.cuda_stream),
        )
        assert status == 0, f"cudaMemcpyAsync failed: {status}"
        # Keep the pinned source alive until the DMA retires.
        self._pending = (source, stream)

    def warm_cross_stream_scheduling(self, ext) -> None:
        """Absorb the one-shot cross-stream scheduling cold start.

        On this platform the FIRST time a long-running spin kernel is in flight
        while another stream issues work, that second operation is held until
        the spin exits; every later pair overlaps normally. Production pays this
        at capture time (PeerFetchSession._warm_publish_flag_scheduling); a test
        that skips it has its own status read blocked for the spin's full
        iteration bound, which then reads as a timeout fault. Run one short
        bounded spin plus a cross-stream read here so the cold start is paid on
        a throwaway sequence number.
        """
        warm = torch.cuda.Stream()
        ext.wait_completion_on_stream(
            self.control_ptr, 0x7FFFFFFF, 2_000_000, warm.cuda_stream
        )
        self.fault_code()
        torch.accelerator.synchronize()
        self._words.zero_()
        torch.accelerator.synchronize()

    def fault_code(self) -> int:
        """Read fault_code, safe to call while a spin may still be in flight."""
        out = torch.empty(1, dtype=torch.int32).pin_memory()
        stream = torch.cuda.Stream()
        cudart = ctypes.CDLL("libcudart.so")
        status = cudart.cudaMemcpyAsync(
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_void_p(int(self._words.data_ptr()) + 8),
            ctypes.c_size_t(4),
            ctypes.c_int(2),  # cudaMemcpyDeviceToHost
            ctypes.c_void_p(stream.cuda_stream),
        )
        assert status == 0, f"cudaMemcpyAsync failed: {status}"
        stream.synchronize()
        return int(out[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_copies_order_on_fetch_landed_not_on_attention():
    """The staged copies wait for the fetch, not for the consuming attention.

    Both are readers of the staging bytes, so ordering the copies behind the
    attention is a false dependency. The worker must therefore make progress
    with no ``signal_consumed`` at all, and must NOT copy before the producer
    releases ``completion_seq``.
    """
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "completion_waiter_address"):
        pytest.skip("peer-fetch extension without the completion waiter")

    torch.accelerator.set_device_index(0)
    device = torch.device("cuda", 0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    pipeline = AdmissionPipeline(lru)

    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    control = _FakeControlBlock(device)
    control.warm_cross_stream_scheduling(ext)
    fetch_seq = 7
    # The ticket's session is where the pipeline reads the control block from.
    prepared = SimpleNamespace(
        staging_cache=staging,
        staging_partition=0,
        fetch_seq=fetch_seq,
        ticket=SimpleNamespace(session=control),
    )
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 0, 0, 0], dtype=torch.int32)

    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=lambda remaps: None,
        page_ids=torch.tensor([[1, 2, 3, 5]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        token_to_req=torch.tensor([0], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(96,),
        access_steps=(100,),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0},
        tokens_per_page=16,
    )

    # The fetch has not landed, so the copies must still be parked on the
    # spin. No signal_consumed is ever sent anywhere in this test: if the
    # worker were still waiting on the attention edge it would never proceed.
    #
    # The wait is deliberately short. The worker owns a dedicated stream, so
    # its spin starts as soon as it is enqueued rather than queueing behind
    # other work; sleeping long enough to be "sure" would just burn through the
    # spin's iteration bound and surface as a timeout fault. A brief window is
    # enough to show the copies have not run, and the fault word is read
    # asynchronously because blocking the host on the worker's stream while the
    # spin is in flight would deadlock.
    time.sleep(0.02)
    assert control.fault_code() == 0, "the spin faulted before the release"

    control.release(fetch_seq)
    pipeline.drain(full=True)
    torch.accelerator.synchronize()

    assert control.fault_code() == 0, "the spin timed out instead of landing"
    assert torch.equal(persistent[10], staging[0])
    assert not pipeline.has_pending


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_selected_victim_copies_wait_for_attention():
    """Evicting a page the step reads adds the consumed-attention edge.

    The fetch has landed before submission, so only the attention edge can
    hold the copy. The model stream sleeps and then rewrites the victim block
    (standing in for attention still using it) before signalling consumed;
    the staged install must land after that write.
    """
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "completion_waiter_address"):
        pytest.skip("peer-fetch extension without the completion waiter")

    torch.accelerator.set_device_index(0)
    device = torch.device("cuda", 0)
    lru = CPP.WorkerLru(
        protected_sink_pages=0, **_hot_policy_kwargs((1, "none", 1.5, True))
    )
    pipeline = AdmissionPipeline(lru)
    staging = torch.arange(4 * 2 * 584, dtype=torch.float32)
    staging = staging.reshape(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    control = _FakeControlBlock(device)
    control.warm_cross_stream_scheduling(ext)
    fetch_seq = 7
    control.release(fetch_seq)
    torch.accelerator.synchronize()
    prepared = SimpleNamespace(
        staging_cache=staging,
        staging_partition=0,
        fetch_seq=fetch_seq,
        ticket=SimpleNamespace(session=control),
    )
    provider = SimpleNamespace(release_after_host_sync=lambda p: None)
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    bt_gpu = bt_cpu.clone().cuda()
    bt_row_lens = torch.tensor([6, 0, 0, 0], dtype=torch.int32)

    # Page 1 carries three top-k slots, resident pages 0/3/4 one each: the
    # only swap evicts page 0 (block 10), which this step reads.
    pipeline.submit(
        prepared=prepared,
        provider=provider,
        worker_patch=None,
        worker_patch_batch=lambda remaps: None,
        page_ids=torch.tensor([[1, 1, 1, 0, 3, 4]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor([[1, 1, 1, -1, -1, -1]], dtype=torch.int32).cuda(),
        token_to_req=torch.tensor([0], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(96,),
        access_steps=(100,),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_gpu,
        block_table_row_lens=bt_row_lens,
        row_index_map={"req-a": 0},
        tokens_per_page=16,
    )
    time.sleep(0.05)
    torch.cuda._sleep(600_000_000)
    persistent[10].fill_(-1.0)
    pipeline.signal_consumed(prepared)
    pipeline.drain(full=True)
    torch.accelerator.synchronize()

    assert control.fault_code() == 0
    assert torch.equal(persistent[10], staging[0])
    state = lru.debug_state("req-a", 0, "layer.0", 0)
    assert state["logical_to_block"].get(1) == 10
    assert 0 not in state["logical_to_block"]
    assert not pipeline.has_pending


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_deferred_mirror_replay_preserves_application_order():
    """Same-page remaps must land in the order the workers applied them.

    The deferred replay groups staged remaps by target row before applying
    them, because staging order is by layer and interleaves rows. That reorder
    must be STABLE: two remaps whose victim/incoming pages overlap leave the
    mirror in whichever state the later one wrote, and that has to match the
    block table the workers already patched. An unstable sort passes every
    single-remap-per-row test and fails only here.
    """
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    torch.accelerator.set_device_index(0)
    pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
    worker = pipeline._worker
    if not worker.mirror_replay_deferred:
        pytest.skip("deferred mirror replay disabled")

    # Two remaps for one row, staged in this order, both writing page 1:
    # the first installs block 100 there, the second evicts it to remote.
    # Applied in order the row ends with -1; reversed it would end with 100.
    def remap(victim, incoming, target):
        entry = CPP.WorkerLRURemapEntry()
        entry.request_id = "req-a"
        entry.request_generation = 0
        entry.layer_name = "layer.0"
        entry.group_idx = 0
        entry.victim_logical_page_id = victim
        entry.logical_page_id = incoming
        entry.target_block_id = target
        return entry

    staged = [remap(0, 1, 100), remap(1, 2, 200)]
    worker.stage_mirror_replay_for_test(staged)

    mirror = {"req-a": SimpleNamespace(block_ids=[[10, 11, 12, 13]])}
    assert worker.replay_mirror_patches(mirror) == 2
    # remap 1: page0 -> remote, page1 -> 100. remap 2: page1 -> remote,
    # page2 -> 200. Order-sensitive at page 1.
    assert mirror["req-a"].block_ids[0] == [-1, -1, 200, 13]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_admission_discard_unblocks_a_fetch_landed_task():
    """The abort path must not deadlock on the fetch-landed spin.

    ``discard`` signals the consumed event to unblock a worker parked on the
    attention edge. A task parked on the fetch-landed spin ignores that
    signal, so the spin has to be satisfiable by the release alone.
    """
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "completion_waiter_address"):
        pytest.skip("peer-fetch extension without the completion waiter")

    torch.accelerator.set_device_index(0)
    device = torch.device("cuda", 0)
    pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))

    staging = torch.zeros(4, 2, 584).cuda()
    persistent = torch.zeros(32, 2, 584).cuda()
    control = _FakeControlBlock(device)
    fetch_seq = 3
    prepared = SimpleNamespace(
        staging_cache=staging,
        staging_partition=0,
        fetch_seq=fetch_seq,
        ticket=SimpleNamespace(session=control),
    )
    bt_cpu = torch.zeros(4, 6, dtype=torch.int32)
    bt_cpu[0, :6] = torch.tensor([10, -1, -1, 12, 13, 14], dtype=torch.int32)
    patch_calls = []

    pipeline.submit(
        prepared=prepared,
        provider=SimpleNamespace(release_after_host_sync=lambda p: None),
        worker_patch=None,
        worker_patch_batch=lambda remaps: patch_calls.append(list(remaps)),
        page_ids=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32).cuda(),
        token_to_req=torch.tensor([0], dtype=torch.int32).cuda(),
        is_valid=torch.tensor([1], dtype=torch.bool).cuda(),
        persistent_kv_cache=persistent,
        layer_name="layer.0",
        group_idx=0,
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(96,),
        access_steps=(100,),
        block_table_cpu=bt_cpu,
        block_table_gpu=bt_cpu.clone().cuda(),
        block_table_row_lens=torch.tensor([6, 0, 0, 0], dtype=torch.int32),
        row_index_map={"req-a": 0},
        tokens_per_page=16,
    )
    # The fetch lands even though the step is being abandoned: the producer
    # owns the published request and completes it regardless.
    control.release(fetch_seq)
    pipeline.discard()
    assert not pipeline.has_pending
    assert patch_calls == []


def test_apply_remap_patches_matches_reference():
    """The native publish-flip API must match the reference scatter+copy.

    Two cells per remap (victim -> -1, incoming -> target) are written into
    the pinned CPU table and one row DMA per touched row carries them to the
    device on the caller's stream; this pins the cell writes and the row
    copy against a plain PyTorch reference, plus the out-of-range guards.
    """
    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if cpp is None:
        pytest.skip("native extension not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the row DMA")

    rows, width = 5, 8
    cpu_a = torch.zeros(rows, width, dtype=torch.int32, pin_memory=True)
    gpu_a = torch.zeros(rows, width, dtype=torch.int32, device="cuda")
    cpu_b = torch.zeros(rows, width, dtype=torch.int32, pin_memory=True)
    gpu_b = torch.zeros(rows, width, dtype=torch.int32, device="cuda")
    row_lens = torch.tensor([3, 5, 8, 2, 6], dtype=torch.int64)
    for row in range(rows):
        for col in range(width):
            value = 10 * row + col
            cpu_a[row, col] = value
            cpu_b[row, col] = value
    gpu_a.copy_(cpu_a)
    gpu_b.copy_(cpu_b)

    patches = [(0, 1, -1), (0, 2, 4), (0, 2, 4), (3, 0, 7), (4, 5, 2)]
    rows_t = torch.tensor([p[0] for p in patches], dtype=torch.int64)
    cols_t = torch.tensor([p[1] for p in patches], dtype=torch.int64)
    vals_t = torch.tensor([p[2] for p in patches], dtype=torch.int64)
    stream = torch.cuda.current_stream()
    cpp.apply_remap_patches(
        table_cpu=cpu_a,
        table_gpu=gpu_a,
        row_lens=row_lens,
        rows=rows_t,
        cols=cols_t,
        vals=vals_t,
        stream=stream.cuda_stream,
    )
    stream.synchronize()

    for row, col, value in patches:
        cpu_b[row, col] = value
        gpu_b[row, : row_lens[row]] = cpu_b[row, : row_lens[row]]
    assert torch.equal(cpu_a.cpu(), cpu_b.cpu())
    assert torch.equal(gpu_a.cpu(), gpu_b.cpu())
    # Cells beyond a row's valid width keep the table's initial content.
    for row in range(rows):
        for col in range(width):
            if col >= row_lens[row]:
                assert gpu_a[row, col].item() == 10 * row + col, (row, col)

    with pytest.raises(Exception, match="out of range"):
        cpp.apply_remap_patches(
            table_cpu=cpu_a,
            table_gpu=gpu_a,
            row_lens=row_lens,
            rows=torch.tensor([rows], dtype=torch.int64),
            cols=torch.tensor([0], dtype=torch.int64),
            vals=torch.tensor([1], dtype=torch.int64),
            stream=stream.cuda_stream,
        )
    with pytest.raises(Exception, match="out of range"):
        cpp.apply_remap_patches(
            table_cpu=cpu_a,
            table_gpu=gpu_a,
            row_lens=row_lens,
            rows=torch.tensor([0], dtype=torch.int64),
            cols=torch.tensor([width], dtype=torch.int64),
            vals=torch.tensor([1], dtype=torch.int64),
            stream=stream.cuda_stream,
        )


def _native_writeback_case(ext, lru, name, byte_stride=1):
    import struct
    from types import SimpleNamespace

    payload = 584
    storages, views, before = [], [], []
    for index in range(3):
        width = 11 + payload * byte_stride + 17 + index * 8
        backing = torch.full((20, 3, width), 211, dtype=torch.uint8)
        view = backing[1::2, :2, 11 : 11 + payload * byte_stride : byte_stride]
        view.copy_(
            ((torch.arange(view.numel()).reshape(view.shape) + index * 71) % 251).to(
                torch.uint8
            )
        )
        before.append(backing.clone())
        storage = backing.cuda()
        storages.append(storage)
        views.append(storage[1::2, :2, 11 : 11 + payload * byte_stride : byte_stride])
    source, persistent, scratch = views
    expected = [storage.clone() for storage in before]
    expected_views = [
        storage[1::2, :2, 11 : 11 + payload * byte_stride : byte_stride]
        for storage in expected
    ]

    cpu_storage = torch.full((6, 12), -901, dtype=torch.int32, pin_memory=True)
    table_cpu = cpu_storage[::2, :8]
    table_cpu[2, :6] = torch.tensor([2, -1, 4, 5, -1, 7])
    table_cpu[0, :5] = torch.tensor([1, 3, -1, 6, 8])
    cpu_before = cpu_storage.clone()
    gpu_storage = cpu_storage.cuda()
    table_gpu = gpu_storage[::2, :8]
    expected_table = cpu_storage.clone()
    expected_rows = expected_table[::2, :8]
    row_indices, row_lens = [2, 0], [5, 0, 6]
    source_slots, scratch_slots, access_steps = [3, 7], [8, 4], [101, 207]
    oracle = WorkerKVLRU(protected_sink_pages=0)
    remaps, py_remaps, states_before, entries = [], [], {}, []
    for i, row_idx in enumerate(row_indices):
        request_id, generation = f"{name}-{i}", 7 + i
        row = table_cpu[row_idx, : row_lens[row_idx]].tolist()
        for gen in (generation - 1, generation):
            for state in (lru, oracle):
                state.sync_row(
                    request_id=request_id,
                    request_generation=gen,
                    layer_name=LAYER_A,
                    group_idx=0,
                    block_row=row,
                    prompt_len=len(row) * 16,
                    tokens_per_page=16,
                    access_step=1,
                )
        kwargs = dict(
            request_id=request_id,
            request_generation=generation,
            layer_name=LAYER_A,
            group_idx=0,
            miss_page_ids=[i + 1],
            selected_page_ids=[j for j, block in enumerate(row) if j and block >= 0],
            access_step=access_steps[i],
        )
        planned, fallback = lru.plan(**kwargs)
        reference, py_fallback = oracle.plan(**kwargs)
        assert len(planned) == 1 and not fallback and not py_fallback
        assert _remap_tuple(planned[0]) == _remap_tuple(reference[0])
        remap = planned[0]
        remaps.append(remap)
        py_remaps.extend(reference)
        for gen in (generation - 1, generation):
            states_before[(request_id, gen)] = _cpp_state_dump(
                lru, request_id, gen, LAYER_A
            )
        target = remap.target_block_id
        expected_views[2][scratch_slots[i]].copy_(expected_views[1][target])
        expected_views[1][target].copy_(expected_views[0][source_slots[i]])
        expected_rows[row_idx, remap.victim_logical_page_id] = -1
        expected_rows[row_idx, remap.logical_page_id] = target
        entries.append(
            [
                (1 << 40) + i + 1,
                generation,
                remap.victim_logical_page_id,
                remap.logical_page_id,
                scratch_slots[i],
            ]
        )
    for remap, step in zip(py_remaps, access_steps):
        oracle.commit([remap], access_step=step)

    descriptor_bytes = ext.writeback_descriptor_bytes()
    descriptor_storage = torch.full(
        (128 + 3 * descriptor_bytes + 128,), 165, dtype=torch.uint8, device="cuda"
    )
    descriptors = descriptor_storage[128:-128]
    descriptors.zero_()
    descriptor_before = descriptor_storage.cpu()
    args = dict(
        source_cache=source,
        persistent_cache=persistent,
        scratch_cache=scratch,
        remaps=remaps,
        source_slots=source_slots,
        scratch_slots=scratch_slots,
        access_steps=access_steps,
        row_indices=row_indices,
        table_cpu=table_cpu,
        table_gpu=table_gpu,
        row_lens=row_lens,
        entries=entries,
        descriptor_ptr=descriptors.data_ptr(),
        descriptor_slots=3,
        descriptor_slot=1,
        layer_index=9,
        required_fetch_seq=700,
        writeback_seq=13,
        stream=torch.cuda.current_stream().cuda_stream,
    )
    # Check the wire ABI, including untouched slots, padding and guard bytes.
    header, entry = struct.Struct("<IIIIQQQii"), struct.Struct("<QIIIII4x")
    assert entry.size == ext.writeback_entry_bytes()
    packed = bytearray(descriptor_before.tolist())
    offset = 128 + descriptor_bytes
    header.pack_into(packed, offset, 1, 2, 9, 0, 13, 700, 0, 0, 0)
    for i, fields in enumerate(entries):
        entry.pack_into(packed, offset + header.size + i * entry.size, *fields, 0)
    return SimpleNamespace(
        args=args,
        lru=lru,
        oracle=oracle,
        storages=storages,
        before=before,
        expected=expected,
        cpu_storage=cpu_storage,
        gpu_storage=gpu_storage,
        cpu_before=cpu_before,
        expected_table=expected_table,
        states_before=states_before,
        descriptor_storage=descriptor_storage,
        descriptor_before=descriptor_before,
        expected_descriptor=torch.tensor(list(packed), dtype=torch.uint8),
    )


@pytest.fixture
def native_writeback():
    from types import SimpleNamespace

    if CPP is None or not hasattr(CPP, "WritebackWorker"):
        pytest.skip("native WritebackWorker extension not built")
    if not torch.cuda.is_available():
        pytest.skip("native writeback byte and ordering tests require CUDA")
    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "writeback_descriptor_bytes"):
        pytest.skip("peer-fetch writeback descriptor ABI extension unavailable")
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.WritebackWorker(lru, 0, capacity=2)
    cases = []

    def make_case(byte_stride=1):
        case = _native_writeback_case(ext, lru, f"wb-{len(cases)}", byte_stride)
        cases.append(case)
        return case

    fixture = SimpleNamespace(
        worker=worker, make_case=make_case, expected_close_error=None
    )
    try:
        yield fixture
    finally:
        # The raw descriptor pointer must stay owned until close retires DMA.
        worker.pause_for_test(False)
        worker.set_delays_for_test(before_process_ms=0, before_record_ms=0)
        if fixture.expected_close_error is None:
            worker.close(timeout_s=5)
        else:
            with pytest.raises(RuntimeError, match=fixture.expected_close_error):
                worker.close(timeout_s=5)


def _assert_native_writeback(case, completed=True, published=True):
    for storage, expected in zip(
        case.storages, case.expected if completed else case.before
    ):
        assert torch.equal(storage.cpu(), expected)
    table = case.expected_table if completed else case.cpu_before
    assert torch.equal(case.cpu_storage, table)
    assert torch.equal(case.gpu_storage.cpu(), table)
    descriptor = (
        case.expected_descriptor if completed and published else case.descriptor_before
    )
    assert torch.equal(case.descriptor_storage.cpu(), descriptor)
    for (request_id, generation), before in case.states_before.items():
        expected = (
            _py_state_dump(case.oracle, request_id, generation, LAYER_A)
            if completed
            else before
        )
        assert _cpp_state_dump(case.lru, request_id, generation, LAYER_A) == expected


def test_writeback_descriptor_abi_matches_peer_fetch():
    ext = _peer_fetch_ext()
    if CPP is None or not hasattr(CPP, "writeback_max_entries") or ext is None:
        pytest.skip("both writeback descriptor ABI extensions are required")
    max_entries = CPP.writeback_max_entries()
    assert max_entries == ext.writeback_max_entries() >= 300
    assert CPP.writeback_descriptor_bytes() == ext.writeback_descriptor_bytes()
    header, entry = 48, ext.writeback_entry_bytes()
    padded = -(-(header + entry * max_entries) // 128) * 128
    assert ext.writeback_descriptor_bytes() == padded
    scratch = torch.zeros((1, 2, 4), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="descriptor entry capacity"):
        CPP.WritebackLedger(scratch, 128, 1, max_entries + 1)


@pytest.mark.parametrize("byte_stride", [1, 2])
def test_native_writeback_copies_strided_payload_and_publishes(
    native_writeback, byte_stride
):
    case = native_writeback.make_case(byte_stride)
    worker = native_writeback.worker
    ticket = worker.submit(**case.args)
    assert ticket == worker.last_submitted == 1
    worker.drain(ticket, timeout_s=5)
    stream = torch.cuda.Stream()
    worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=5)
    stream.synchronize()
    _assert_native_writeback(case)
    assert worker.completed() == [ticket]
    assert worker.completed() == []


def test_native_writeback_paused_queue_is_not_local_completion(native_writeback):
    case = native_writeback.make_case()
    worker = native_writeback.worker
    worker.pause_for_test(True)
    ticket = worker.submit(**case.args)
    assert worker.completed() == []
    with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
        worker.drain(ticket, timeout_s=0.02)
    stream = torch.cuda.Stream()
    with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
        worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=0.02)
    _assert_native_writeback(case, completed=False)
    worker.pause_for_test(False)
    worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=5)
    stream.synchronize()
    _assert_native_writeback(case)
    assert worker.completed() == [ticket]


def test_native_writeback_progresses_while_caller_holds_gil(native_writeback):
    case = native_writeback.make_case()
    worker = native_writeback.worker
    worker.pause_for_test(True)
    worker.set_delays_for_test(before_process_ms=200, before_record_ms=0)
    ticket = worker.submit(**case.args)
    assert worker.completed() == []
    # This native condition-variable wait deliberately does NOT release the GIL.
    worker.wait_host_done_holding_gil_for_test(ticket, timeout_s=5)
    assert worker.completed() == [ticket]
    stream = torch.cuda.Stream()
    worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=5)
    stream.synchronize()
    _assert_native_writeback(case)


def test_native_writeback_event_reuse_preserves_ticket_identity(native_writeback):
    worker = native_writeback.worker
    stream = torch.cuda.Stream()
    old_cases = [native_writeback.make_case(), native_writeback.make_case()]
    old_tickets = [worker.submit(**case.args) for case in old_cases]
    worker.wait_on_stream(stream.cuda_stream, old_tickets[-1], timeout_s=5)
    stream.synchronize()
    assert worker.completed() == old_tickets

    new = native_writeback.make_case()
    worker.pause_for_test(True)
    worker.set_delays_for_test(before_process_ms=0, before_record_ms=200)
    latest = worker.submit(**new.args)
    # Fill both slots first, so the next ticket must reuse a retired slot.
    for ticket in old_tickets:
        worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=0.02)
    with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
        worker.wait_on_stream(stream.cuda_stream, latest, timeout_s=0.02)
    started = time.monotonic()
    worker.pause_for_test(False)
    worker.wait_on_stream(stream.cuda_stream, latest, timeout_s=5)
    assert time.monotonic() - started >= 0.1
    stream.synchronize()
    for case in [*old_cases, new]:
        _assert_native_writeback(case)
    assert worker.completed() == [latest]


def test_native_writeback_fifo_and_bounded_capacity_reuse(native_writeback):
    worker = native_writeback.worker
    stream = torch.cuda.Stream()
    last = 0
    for _ in range(4):
        cases = [native_writeback.make_case(), native_writeback.make_case()]
        worker.pause_for_test(True)
        tickets = [worker.submit(**case.args) for case in cases]
        assert tickets == [last + 1, last + 2]
        assert worker.last_submitted == tickets[-1]
        assert worker.completed() == []
        worker.pause_for_test(False)
        worker.drain(timeout_s=5)
        worker.wait_on_stream(stream.cuda_stream, timeout_s=5)
        stream.synchronize()
        assert worker.completed() == tickets
        assert worker.completed() == []
        for case in cases:
            _assert_native_writeback(case)
        last = tickets[-1]


@pytest.mark.parametrize(
    "bad_field",
    [
        "source_dtype",
        "source_device",
        "source_shape",
        "zero_stride",
        "source_slot",
        "scratch_slots",
        "access_steps",
        "row_indices",
        "row_lens",
        "table_cpu",
        "table_gpu",
        "descriptor_ptr",
        "descriptor_slot",
        "writeback_seq",
        "entries",
        "entry_generation",
        "entry_scratch",
        "too_many_entries",
    ],
)
def test_native_writeback_submit_validation_has_no_side_effects(
    native_writeback, bad_field
):
    case = native_writeback.make_case()
    worker = native_writeback.worker
    bad = dict(case.args)
    if bad_field == "source_dtype":
        bad["source_cache"] = bad["source_cache"].float()
    elif bad_field == "source_device":
        bad["source_cache"] = bad["source_cache"].cpu()
    elif bad_field == "source_shape":
        bad["source_cache"] = bad["source_cache"][:, :, :-1]
    elif bad_field == "zero_stride":
        bad["source_cache"] = bad["source_cache"][:1].expand(10, -1, -1)
    elif bad_field == "source_slot":
        bad["source_slots"] = [3, 10]
    elif bad_field in ("scratch_slots", "access_steps", "entries"):
        bad[bad_field] = bad[bad_field][:-1]
    elif bad_field == "row_indices":
        bad["row_indices"] = [2, 3]
    elif bad_field == "row_lens":
        bad["row_lens"] = [5, 0, 9]
    elif bad_field == "table_cpu":
        bad["table_cpu"] = bad["table_cpu"].long()
    elif bad_field == "table_gpu":
        bad["table_gpu"] = bad["table_gpu"].cpu()
    elif bad_field == "descriptor_ptr":
        bad["descriptor_ptr"] = 0
    elif bad_field == "descriptor_slot":
        bad["descriptor_slot"] = bad["descriptor_slots"]
    elif bad_field == "writeback_seq":
        bad["writeback_seq"] = 0
    elif bad_field in ("entry_generation", "entry_scratch"):
        bad["entries"] = [list(entry) for entry in bad["entries"]]
        bad["entries"][1][1 if bad_field == "entry_generation" else 4] += 1
    elif bad_field == "too_many_entries":
        for field in (
            "remaps",
            "source_slots",
            "scratch_slots",
            "access_steps",
            "row_indices",
            "entries",
        ):
            bad[field] = [bad[field][0]] * (CPP.writeback_max_entries() + 1)
    with pytest.raises((ValueError, RuntimeError)):
        worker.submit(**bad)
    assert worker.last_submitted == 0
    assert worker.completed() == []
    _assert_native_writeback(case, completed=False)
    ticket = worker.submit(**case.args)
    assert ticket == 1
    stream = torch.cuda.Stream()
    worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=5)
    stream.synchronize()
    _assert_native_writeback(case)


def test_native_writeback_publish_failure_preserves_success_prefix(native_writeback):
    worker = native_writeback.worker
    success, failed = native_writeback.make_case(), native_writeback.make_case()
    first = worker.submit(**success.args)
    worker.drain(first, timeout_s=5)

    error = "injected writeback publication failure"
    native_writeback.expected_close_error = error
    worker.pause_for_test(True)
    worker.fail_before_publish_for_test(True)
    torch.cuda._sleep(100_000_000)
    inputs_ready = torch.cuda.Event()
    inputs_ready.record()
    second = worker.submit(**failed.args)
    worker.pause_for_test(False)
    with pytest.raises(RuntimeError, match=error):
        worker.drain(second, timeout_s=5)
    assert worker.completed() == [first]
    assert worker.completed() == []
    with pytest.raises(RuntimeError, match=error):
        worker.submit(**failed.args)
    assert worker.last_submitted == second

    # Failure did not record a done event, so close must retire the stream itself.
    with pytest.raises(RuntimeError, match=error):
        worker.close(timeout_s=5)
    assert inputs_ready.query()
    _assert_native_writeback(success)
    _assert_native_writeback(failed, published=False)
    assert worker.completed() == []


def test_native_writeback_close_retires_paused_and_queued_work(native_writeback):
    worker = native_writeback.worker
    cases = [native_writeback.make_case(), native_writeback.make_case()]
    worker.pause_for_test(True)
    # Queued copies must also respect the caller stream's input-ready edge.
    torch.cuda._sleep(100_000_000)
    inputs_ready = torch.cuda.Event()
    inputs_ready.record()
    tickets = [worker.submit(**case.args) for case in cases]
    worker.close(timeout_s=5)
    assert inputs_ready.query()
    assert worker.completed() == tickets
    for case in cases:
        _assert_native_writeback(case)
    assert worker.completed() == []
    worker.close(timeout_s=5)
    with pytest.raises(RuntimeError, match="closed|stopped"):
        worker.submit(**cases[0].args)


def test_native_writeback_close_rejects_blocked_submit(native_writeback):
    import threading

    worker = native_writeback.worker
    cases = [native_writeback.make_case() for _ in range(3)]
    worker.pause_for_test(True)
    tickets = [worker.submit(**case.args) for case in cases[:2]]
    results = []

    def submit():
        try:
            results.append(worker.submit(**cases[2].args))
        except RuntimeError as error:
            results.append(error)

    thread = threading.Thread(target=submit, daemon=True)
    thread.start()
    try:
        worker.wait_capacity_waiter_for_test(timeout_s=5)
        worker.close(timeout_s=5)
    finally:
        worker.pause_for_test(False)
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(results) == 1 and isinstance(results[0], RuntimeError)
    assert "closed to submissions" in str(results[0])
    assert worker.last_submitted == tickets[-1]
    assert worker.completed() == tickets
    for case in cases[:2]:
        _assert_native_writeback(case)
    _assert_native_writeback(cases[2], completed=False)


def test_native_writeback_failure_does_not_publish_and_close_retires_dma(
    native_writeback,
):
    worker = native_writeback.worker
    successful = native_writeback.make_case()
    first = worker.submit(**successful.args)
    stream = torch.cuda.Stream()
    worker.wait_on_stream(stream.cuda_stream, first, timeout_s=5)
    stream.synchronize()

    failed = native_writeback.make_case()
    error = "injected writeback publication failure"
    native_writeback.expected_close_error = error
    worker.fail_before_publish_for_test(True)
    torch.cuda._sleep(100_000_000)
    inputs_ready = torch.cuda.Event()
    inputs_ready.record()
    second = worker.submit(**failed.args)
    with pytest.raises(RuntimeError, match=error):
        worker.drain(second, timeout_s=5)
    assert worker.completed() == [first]
    assert worker.completed() == []
    with pytest.raises(RuntimeError, match=error):
        worker.submit(**failed.args)
    assert worker.last_submitted == second
    with pytest.raises(RuntimeError, match=error):
        worker.close(timeout_s=5)
    assert inputs_ready.query()
    _assert_native_writeback(successful)
    _assert_native_writeback(failed, published=False)


@pytest.fixture
def s1_ledger():
    if CPP is None or not hasattr(CPP, "WritebackLedger"):
        pytest.skip("private WritebackLedger extension not built")

    def create(
        slots=4,
        entries=32,
        descriptors=2,
        tasks=8,
        completions=16,
        ready=True,
    ):
        scratch = torch.full((slots, 2, 4), 123, dtype=torch.uint8)
        ledger = CPP.WritebackLedger(
            scratch,
            128,
            descriptors,
            entries,
            task_capacity=tasks,
            completion_capacity=completions,
        )
        if ready:
            ledger.activate({LAYER_A: 0, LAYER_B: 3})
        return ledger

    return create


def _s1_spec(layer=LAYER_A, request="req", pages=2, compact=True):
    spec = CPP.WritebackTaskSpec()
    spec.layer_name = layer
    spec.request_ids = [request]
    spec.request_generations = [2]
    spec.producer_ids = [101]
    spec.row_indices = [0]
    spec.row_lens = [pages * 2]
    spec.table_cpu = torch.tensor(
        [list(range(pages)) + [-1] * pages],
        dtype=torch.int32,
    )
    spec.source_cache = torch.full((pages + 2, 2, 4), 99, dtype=torch.uint8)
    spec.persistent_cache = torch.zeros((max(pages, 1), 2, 4), dtype=torch.uint8)
    spec.staging_slot_base = 2
    spec.staging_slot_count = pages
    spec.required_fetch_seq = 73
    spec.compact_slots = compact
    return spec


def _s1_multi_spec(compact=True):
    spec = _s1_spec(layer=LAYER_B, pages=5, compact=compact)
    spec.group_idx = 7
    spec.request_ids = ["row-two", "row-zero", "empty-row"]
    spec.request_generations = [7, 3, 5]
    spec.producer_ids = [202, 101, 303]
    spec.row_indices = [2, 0, 1]
    spec.row_lens = [5, 4, 0]
    storage = torch.full((6, 14), 901, dtype=torch.int32)
    spec.table_cpu = storage[::2, ::2]
    spec.table_cpu[2, :5] = torch.tensor([2, 3, -1, -1, -1])
    spec.table_cpu[0, :4] = torch.tensor([0, 1, -1, -1])
    return spec


def _s1_plan(spec, ledger, ticket):
    lru = CPP.WorkerLru(protected_sink_pages=0)
    rows = ledger.block_rows(ticket)
    # Keep the planner's protected tail outside these synthetic candidates.
    planner_rows = [row + [-1] for row in rows]
    plans = lru.admit_plan(
        spec.layer_name,
        spec.group_idx,
        spec.request_ids,
        spec.request_generations,
        [len(row) * 2 for row in planner_rows],
        [5] * len(rows),
        planner_rows,
        [[] for _ in rows],
        [[i for i, block in enumerate(row) if block == -1] for row in rows],
        2,
        True,
        pinned_by_req=ledger.planning_pins(ticket),
    )
    return [
        CPP.AdmitPlanResult(
            p.request_id,
            p.request_generation,
            p.access_step,
            p.remaps,
            p.fallback,
            spec.row_indices[i],
            spec.row_lens[i],
        )
        for i, p in enumerate(plans)
    ]


def _s1_submit(ledger, spec):
    submission = ledger.try_submit(spec)
    assert submission.status == "accepted"
    return submission.ticket


def _s1_reserve(ledger, spec):
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    slots = []
    if not spec.compact_slots:
        slots = [
            spec.staging_slot_base + remap.compact_slot
            for plan in plans
            for remap in plan.remaps
        ]
    ledger.set_plan(ticket, plans, slots)
    ledger.mark_armed(ticket)
    return ticket, ledger.reserve(ticket)


def _s1_enqueue(ledger, ticket):
    ledger.mark_started(ticket)
    ledger.mark_host_enqueued(ticket)
    ledger.mark_inputs_retired(ticket)
    ledger.mark_gpu_retired(ticket)


def _s1_ack(ledger, batch):
    if batch.remaps:
        assert ledger.observe_ack(
            ledger.incarnation,
            batch.descriptor_slot,
            batch.writeback_seq,
            0,
            batch.writeback_seq,
        )


def _s1_replay_all(ledger):
    for result in ledger.results():
        n = 0 if result.cancelled else len(result.remaps)
        ledger.confirm_result(result.order, n, n, terminal_consumed=result.terminal)


def test_s1_queued_identity_visible_before_reservation(s1_ledger):
    ledger = s1_ledger()
    spec = _s1_spec()
    spec.warm_pins = [[0]]
    ticket = _s1_submit(ledger, spec)
    state = ledger.snapshot()
    assert state.has_inflight and state.queued_jobs == 1
    assert state.metrics["pending"] == 0 and state.free_scratch_slots == 4
    assert state.pending_request_ids == {"req"}
    assert state.pins == {("req", 2, LAYER_A, 0, 0)}
    spec.request_ids = ["mutated"]
    assert ledger.snapshot().pending_request_ids == {"req"}
    ledger.cancel(ticket)
    assert not ledger.results()[0].terminal
    ledger.mark_inputs_retired(ticket)
    assert ledger.snapshot().has_inflight
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "slots,entries,pages",
    [(1, 32, 3), (4, 2, 4), (40, 32, 40), (1, 1, 0)],
)
def test_s1_partial_admission_does_not_touch_bytes_or_tables(
    s1_ledger,
    compact,
    slots,
    entries,
    pages,
):
    ledger = s1_ledger(slots=slots, entries=entries)
    spec = _s1_spec(pages=pages, compact=compact)
    tensors = (spec.table_cpu, spec.source_cache, spec.persistent_cache)
    before = [tensor.clone() for tensor in tensors]
    ticket, batch = _s1_reserve(ledger, spec)
    accepted = min(pages, slots, entries)
    assert len(batch.remaps) == accepted
    assert batch.scratch_slots == list(range(accepted))
    assert batch.source_slots == list(range(2, 2 + accepted))
    assert batch.results[0].fallback == list(range(pages + accepted, pages * 2))
    assert ledger.snapshot().metrics["pending"] == accepted
    for value, expected in zip(tensors, before):
        torch.testing.assert_close(value, expected)
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    assert ledger.snapshot().metrics["committed"] == accepted
    assert ledger.snapshot().free_scratch_slots == slots
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("seed", range(4))
def test_s1_ledger_differential_reserve_release(seed, s1_ledger):
    from vllm.v1.unified_kv.peer_fetch import PeerFetchSession
    from vllm.v1.unified_kv.replacement import (
        PendingRemapCoordinator,
        PendingRemapKey,
        ReplacementScratchArena,
    )

    rng = random.Random(seed)
    ledger = s1_ledger(slots=3, entries=2)
    scratch = ReplacementScratchArena(
        num_slots=3,
        storage_block_size=2,
        payload_width=4,
    )
    reference = PendingRemapCoordinator(scratch)
    session = object.__new__(PeerFetchSession)
    session._writeback_enabled = True
    session._writeback_descriptor_slots = 2
    session._writeback_inflight = {}
    session._writeback_next_seq = 0
    active = []

    def retire(index):
        ticket, batch, keys = active.pop(index)
        _s1_ack(ledger, batch)
        if keys:
            reference.take_descriptor_keys(batch.descriptor_slot, batch.writeback_seq)
            reference.complete_many([(key, True) for key in keys])
            session.cancel_writeback_descriptor(
                batch.descriptor_slot,
                batch.writeback_seq,
            )
        _s1_replay_all(ledger)

    for step in range(80):
        if active and (len(active) >= 8 or rng.random() < 0.45):
            retire(rng.randrange(len(active)))
        else:
            layer = rng.choice([LAYER_A, LAYER_B])
            spec = _s1_spec(layer=layer, request=f"req-{step}", pages=rng.randrange(5))
            ticket = _s1_submit(ledger, spec)
            plans = _s1_plan(spec, ledger, ticket)
            ledger.set_plan(ticket, plans)
            ledger.mark_armed(ticket)
            batch = ledger.reserve(ticket)
            reserved = None
            keys = []
            expected_slots = []
            rejected = list(plans[0].fallback)
            for remap in plans[0].remaps:
                if reserved is None:
                    reserved = session.reserve_writeback_descriptor(
                        0 if layer == LAYER_A else 3,
                    )
                    if reserved is None:
                        rejected.append(remap.logical_page_id)
                        continue
                if len(keys) >= 2:
                    rejected.append(remap.logical_page_id)
                    continue
                key = PendingRemapKey(
                    remap.request_id,
                    remap.request_generation,
                    layer,
                    0,
                    remap.logical_page_id,
                    remap.victim_logical_page_id,
                    remap.target_block_id,
                )
                item = reference.reserve(
                    key,
                    required_fetch_seq=73,
                    writeback_seq=reserved[1],
                )
                if item is None:
                    rejected.append(remap.logical_page_id)
                    if not keys:
                        session.cancel_writeback_descriptor(*reserved)
                        reserved = None
                    continue
                reference.bind_native_source(
                    key,
                    source_cache=spec.source_cache,
                    source_slot=2 + remap.compact_slot,
                    persistent_cache=spec.persistent_cache,
                )
                keys.append(key)
                expected_slots.append(item.scratch_slot)
            assert batch.scratch_slots == expected_slots
            assert batch.results[0].fallback == rejected
            if keys:
                assert (batch.descriptor_slot, batch.writeback_seq) == reserved
                reference.register_descriptor(*reserved, keys)
                reference.mark_native_copies_enqueued(keys)
            _s1_enqueue(ledger, ticket)
            active.append((ticket, batch, keys))
        state = ledger.snapshot()
        assert state.free_scratch_slots == scratch.free_slots
        assert state.metrics["pending"] == len(reference.pending)
        assert state.metrics["committed"] == reference.committed_writebacks
        assert state.metrics["transient_fallbacks"] == reference.transient_fallbacks
        assert state.next_seq == session._writeback_next_seq
        assert state.pins == reference.pinned_page_keys
        assert state.descriptors == reference.descriptor_snapshot()
    while active:
        retire(0)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


def _s1_snapshot(ledger):
    snapshot = ledger.snapshot()
    # The two bounded-wait counters measure what the caller did, not the state
    # the ledger owns: they advance monotonically on every blocking wait, so a
    # "state unchanged" comparison must not include them. Their own units are
    # asserted directly against snapshot().metrics elsewhere.
    metrics = {
        name: value
        for name, value in snapshot.metrics.items()
        if name not in ("bounded_wait_count", "bounded_wait_time_ns")
    }
    return {
        name: metrics if name == "metrics" else getattr(snapshot, name)
        for name in (
            "metrics",
            "pending_request_ids",
            "pins",
            "descriptors",
            "free_scratch_slots",
            "queued_jobs",
            "unreplayed_records",
            "execution_slots",
            "next_seq",
            "has_inflight",
            "ready",
            "closed",
            "failure",
        )
    }


def _s1_replace_plan(plan, **changes):
    fields = {
        name: getattr(plan, name)
        for name in (
            "request_id",
            "request_generation",
            "access_step",
            "remaps",
            "fallback",
            "row_index",
            "row_length",
        )
    }
    fields.update(changes)
    return CPP.AdmitPlanResult(**fields)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("layer_name", "unknown", "unknown negotiated layer"),
        ("group_idx", -1, "invalid writeback request arrays"),
        ("required_fetch_seq", -1, "invalid writeback request arrays"),
        ("request_ids", [""], "invalid request identity or generation"),
        ("request_generations", [-1], "invalid request identity or generation"),
        ("request_generations", [1 << 32], "invalid request identity or generation"),
        ("producer_ids", [0], "invalid request identity or generation"),
        ("request_generations", [], "invalid writeback request arrays"),
        ("producer_ids", [], "invalid writeback request arrays"),
        ("row_indices", [], "invalid writeback request arrays"),
        ("row_lens", [], "invalid writeback request arrays"),
        ("warm_pins", [[], []], "invalid writeback request arrays"),
        ("row_indices", [-1], "row index or length out of range"),
        ("row_indices", [1], "row index or length out of range"),
        ("row_lens", [-1], "row index or length out of range"),
        ("row_lens", [5], "row index or length out of range"),
        ("warm_pins", [[-1]], "warm pin outside row"),
        ("warm_pins", [[4]], "warm pin outside row"),
        ("staging_slot_base", -1, "staging partition out of range"),
        ("staging_slot_count", 3, "staging partition out of range"),
    ],
)
def test_s1_invalid_spec_does_not_allocate_ticket(s1_ledger, field, value, error):
    ledger = s1_ledger(slots=1)
    spec = _s1_spec()
    setattr(spec, field, value)
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match=error):
        ledger.try_submit(spec)
    assert _s1_snapshot(ledger) == before
    ticket = _s1_submit(ledger, _s1_spec())
    assert ticket.sequence == 1
    ledger.cancel(ticket)
    ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("field", ["request_ids", "producer_ids", "row_indices"])
def test_s1_duplicate_batch_identity_is_rejected(s1_ledger, field):
    ledger = s1_ledger()
    spec = _s1_spec()
    spec.request_ids = ["req-a", "req-b"]
    spec.request_generations = [2, 2]
    spec.producer_ids = [101, 102]
    spec.row_indices = [0, 1]
    spec.row_lens = [4, 4]
    spec.table_cpu = spec.table_cpu.repeat(2, 1)
    values = getattr(spec, field)
    setattr(spec, field, [values[0], values[0]])
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="identity|row index"):
        ledger.try_submit(spec)
    assert _s1_snapshot(ledger) == before
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("request_id", "other", "remap identity or generation mismatch"),
        ("request_generation", 3, "remap identity or generation mismatch"),
        ("layer_name", LAYER_B, "remap identity or generation mismatch"),
        ("group_idx", 1, "remap identity or generation mismatch"),
        ("target_block_id", -1, "page or target block out of range"),
        ("target_block_id", 3, "page or target block out of range"),
        ("target_block_id", 1, "expected-old mapping mismatch"),
        ("victim_logical_page_id", -1, "page or target block out of range"),
        ("logical_page_id", 6, "page or target block out of range"),
        ("logical_page_id", 2, "page or target block out of range"),
        ("compact_slot", -1, "invalid compact source offset"),
        ("compact_slot", 3, "invalid compact source offset"),
        ("warm_victim", 2, "remap intersects warm pins"),
        ("warm_logical", 5, "remap intersects warm pins"),
    ],
)
def test_s1_validates_last_remap_before_partial_reservation(
    s1_ledger,
    field,
    value,
    error,
):
    ledger = s1_ledger(slots=1, entries=1)
    spec = _s1_spec(pages=3)
    if field.startswith("warm_"):
        spec.warm_pins = [[value]]
    ticket = _s1_submit(ledger, spec)
    remaps = []
    for page in range(3):
        remap = CPP.WorkerLRURemapEntry()
        remap.request_id = "req"
        remap.request_generation = 2
        remap.layer_name = LAYER_A
        remap.group_idx = 0
        remap.victim_logical_page_id = page
        remap.logical_page_id = 3 + page
        remap.target_block_id = page
        remap.compact_slot = page
        remaps.append(remap)
    if not field.startswith("warm_"):
        setattr(remaps[-1], field, value)
    plan = CPP.AdmitPlanResult("req", 2, 5, remaps, [], 0, 6)
    ledger.mark_armed(ticket)
    before = _s1_snapshot(ledger)
    task_before = ledger.task_state(ticket)
    with pytest.raises(RuntimeError, match=error):
        ledger.set_plan(ticket, [plan])
    assert _s1_snapshot(ledger) == before
    assert ledger.task_state(ticket) == task_before
    assert before["next_seq"] == 0
    assert before["metrics"]["pending"] == 0
    with pytest.raises(RuntimeError, match="ready, armed, unreserved"):
        ledger.reserve(ticket)
    ledger.cancel(ticket)
    ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("request_id", "other"),
        ("request_generation", 3),
        ("row_index", 1),
        ("row_length", 3),
        ("access_step", -1),
    ],
)
def test_s1_plan_identity_validation_is_atomic(s1_ledger, field, value):
    ledger = s1_ledger(slots=1)
    spec = _s1_spec()
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    bad = _s1_replace_plan(plans[0], **{field: value})
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="plan identity, generation or row"):
        ledger.set_plan(ticket, [bad])
    assert _s1_snapshot(ledger) == before
    assert not ledger.task_state(ticket)["plan_ready"]
    ledger.set_plan(ticket, plans)
    ledger.mark_armed(ticket)
    batch = ledger.reserve(ticket)
    assert batch.writeback_seq == 1
    assert len(batch.remaps) == 1
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("compact", [False, True])
def test_s1_duplicate_source_rejected_before_partial_reservation(s1_ledger, compact):
    ledger = s1_ledger(slots=1, entries=1)
    spec = _s1_spec(pages=3, compact=compact)
    ticket = _s1_submit(ledger, spec)
    remaps = []
    for page in range(3):
        remap = CPP.WorkerLRURemapEntry()
        remap.request_id = "req"
        remap.request_generation = 2
        remap.layer_name = LAYER_A
        remap.group_idx = 0
        remap.victim_logical_page_id = page
        remap.logical_page_id = 3 + page
        remap.target_block_id = page
        remap.compact_slot = page if page < 2 else 0
        remaps.append(remap)
    plan = CPP.AdmitPlanResult("req", 2, 5, remaps, [], 0, 6)
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="duplicate writeback source slot"):
        ledger.set_plan(ticket, [plan], [] if compact else [2, 3, 2])
    assert _s1_snapshot(ledger) == before
    assert not ledger.task_state(ticket)["plan_ready"]
    ledger.cancel(ticket)
    ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("slots", [[2], [2, 3, 3], [2, 1], [2, 4]])
def test_s1_absolute_sources_are_validated_before_reservation(s1_ledger, slots):
    ledger = s1_ledger(slots=1)
    spec = _s1_spec(compact=False)
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="absolute source slot"):
        ledger.set_plan(ticket, plans, slots)
    assert _s1_snapshot(ledger) == before
    assert not ledger.task_state(ticket)["plan_ready"]
    ledger.cancel(ticket)
    ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "alias", ["table", "persistent", "layer", "external_table", "external_cache"]
)
def test_s1_predecessor_gate_precedes_row_snapshot(s1_ledger, alias):
    ledger = s1_ledger()
    first_spec = _s1_spec(request="first", pages=1)
    first, first_batch = _s1_reserve(ledger, first_spec)
    next_spec = _s1_spec(layer=LAYER_B, request="next", pages=1)
    if alias == "table":
        next_spec.table_cpu = first_spec.table_cpu.view(1, 2)
    elif alias == "persistent":
        next_spec.persistent_cache = first_spec.persistent_cache.view(1, 2, 4)
    elif alias in ("external_table", "external_cache"):
        field = "table_cpu" if alias == "external_table" else "persistent_cache"
        source = getattr(first_spec, field)
        wrapped = torch.from_numpy(source.numpy())
        assert source.data_ptr() == wrapped.data_ptr()
        assert source.untyped_storage()._cdata != wrapped.untyped_storage()._cdata
        setattr(next_spec, field, wrapped)
    else:
        next_spec.layer_name = LAYER_A
    before = _s1_snapshot(ledger)
    rejected = ledger.try_submit(next_spec)
    assert rejected.status == "predecessor_pending"
    assert rejected.predecessor.sequence == first.sequence
    assert rejected.predecessor.incarnation == first.incarnation
    assert rejected.wait_phase == "host_enqueued"
    assert _s1_snapshot(ledger) == before
    ledger.mark_started(first)
    assert ledger.try_submit(next_spec).status == "predecessor_pending"

    # Simulate the predecessor's host patch before publishing host completion.
    next_spec.table_cpu[0] = torch.tensor([-1, 0], dtype=torch.int32)
    ledger.mark_host_enqueued(first)
    following = _s1_submit(ledger, next_spec)
    assert following.sequence == first.sequence + 1
    assert ledger.block_rows(following) == [[-1, 0]]
    assert ledger.block_rows(first) == [[0, -1]]
    copied = ledger.block_rows(following)
    copied[0][0] = 77
    next_spec.table_cpu[0, 0] = 88
    assert ledger.block_rows(following) == [[-1, 0]]
    ledger.cancel(following)
    ledger.mark_inputs_retired(following)
    ledger.mark_inputs_retired(first)
    ledger.mark_gpu_retired(first)
    _s1_ack(ledger, first_batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("layout", ["stacked", "strided", "overlap", "empty"])
def test_s1_predecessor_checks_table_view_bytes(s1_ledger, layout):
    ledger = s1_ledger()
    first_spec = _s1_spec(request="first", pages=0 if layout == "empty" else 2)
    next_spec = _s1_spec(
        layer=LAYER_B, request="next", pages=0 if layout == "empty" else 2
    )
    backing = torch.zeros((4, 16), dtype=torch.int32)
    if layout == "stacked":
        first_spec.table_cpu, next_spec.table_cpu = backing[:1], backing[1:2]
    elif layout == "strided":
        first_spec.table_cpu, next_spec.table_cpu = backing[:1, ::2], backing[2:3, ::2]
    elif layout == "overlap":
        first_spec.table_cpu, next_spec.table_cpu = backing[:1, :8], backing[:1, 2:10]
    else:
        first_spec.table_cpu = next_spec.table_cpu = backing[:1, :0]
    first = _s1_submit(ledger, first_spec)
    before = _s1_snapshot(ledger)
    submission = ledger.try_submit(next_spec)
    tickets = [first]
    if layout == "overlap":
        assert submission.status == "predecessor_pending"
        assert submission.wait_phase == "host_enqueued"
        assert _s1_snapshot(ledger) == before
    else:
        assert submission.status == "accepted"
        assert not ledger.task_state(first)["host_enqueued"]
        tickets.append(submission.ticket)
    for ticket in tickets:
        ledger.cancel(ticket)
        ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "stride_a,stride_b,offset_a,offset_b,inner,disjoint",
    [
        (16, 16, 0, 8, (4, 1), True),
        (16, 16, 8, 0, (4, 1), True),
        (16, 16, 3, 11, (4, 1), True),
        (16, 16, 0, 7, (4, 1), False),
        (16, 16, 0, 16, (4, 1), False),
        (16, 16, 0, 24, (4, 1), True),
        (16, 16, 0, 25, (4, 1), False),
        (16, 16, 0, 0, (4, 1), False),
        (16, 24, 0, 8, (4, 1), False),
        (32, 32, 0, 8, (8, 2), False),
    ],
)
def test_s1_predecessor_checks_packed_page_windows(
    s1_ledger,
    stride_a,
    stride_b,
    offset_a,
    offset_b,
    inner,
    disjoint,
):
    ledger = s1_ledger()
    first_spec = _s1_spec(request="first")
    next_spec = _s1_spec(layer=LAYER_B, request="next")
    backing = torch.zeros(256, dtype=torch.uint8)
    first_spec.persistent_cache = backing.as_strided(
        (3, 2, 4), (stride_a, *inner), offset_a
    )
    next_spec.persistent_cache = backing.as_strided(
        (3, 2, 4), (stride_b, *inner), offset_b
    )
    first = _s1_submit(ledger, first_spec)
    before = _s1_snapshot(ledger)
    submission = ledger.try_submit(next_spec)
    tickets = [first]
    if disjoint:
        assert submission.status == "accepted"
        assert not ledger.task_state(first)["host_enqueued"]
        tickets.append(submission.ticket)
    else:
        assert submission.status == "predecessor_pending"
        assert submission.predecessor.sequence == first.sequence
        assert submission.wait_phase == "host_enqueued"
        assert _s1_snapshot(ledger) == before
    for ticket in tickets:
        ledger.cancel(ticket)
        ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


def test_s1_disjoint_cache_proof_matches_enumerated_bytes(s1_ledger):
    import itertools

    rng = random.Random(73)
    backing = torch.zeros(2048, dtype=torch.uint8)
    accepted = rejected = 0
    for _ in range(120):
        ledger = s1_ledger()
        specs = [_s1_spec(request="first"), _s1_spec(layer=LAYER_B, request="next")]
        byte_sets = []
        stride = rng.choice([8, 16, 24, 32])
        for spec in specs:
            sizes = (rng.randint(2, 5), 2, 4)
            strides = (stride, 4, 1) if rng.randrange(3) else (stride, 8, 2)
            offset = rng.randrange(64)
            spec.persistent_cache = backing.as_strided(sizes, strides, offset)
            byte_sets.append(
                {
                    offset + sum(i * s for i, s in zip(index, strides, strict=True))
                    for index in itertools.product(*(range(size) for size in sizes))
                }
            )
        first = _s1_submit(ledger, specs[0])
        submission = ledger.try_submit(specs[1])
        tickets = [first]
        if submission.status == "accepted":
            accepted += 1
            assert byte_sets[0].isdisjoint(byte_sets[1])
            tickets.append(submission.ticket)
        else:
            rejected += 1
            assert submission.status == "predecessor_pending"
        for ticket in tickets:
            ledger.cancel(ticket)
            ledger.mark_inputs_retired(ticket)
        _s1_replay_all(ledger)
        ledger.close(remote_stopped=True)
    assert accepted and rejected


def test_s1_planning_pins_are_a_stable_identity_scoped_snapshot(s1_ledger):
    ledger = s1_ledger()
    first, batch = _s1_reserve(ledger, _s1_spec())
    _s1_enqueue(ledger, first)
    next_spec = _s1_spec(pages=3)
    next_spec.warm_pins = [[5]]
    following = _s1_submit(ledger, next_spec)
    expected = [[0, 1, 2, 3, 5]]
    assert ledger.planning_pins(following) == expected
    copied = ledger.planning_pins(following)
    copied[0].clear()
    next_spec.warm_pins = [[4]]
    assert ledger.planning_pins(following) == expected
    other_spec = _s1_spec(layer=LAYER_B, pages=3)
    other = _s1_submit(ledger, other_spec)
    assert ledger.planning_pins(other) == [[]]
    _s1_ack(ledger, batch)
    assert ledger.planning_pins(following) == expected
    for ticket in (following, other):
        ledger.cancel(ticket)
        ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("boundary", ["reserve", "mark_started"])
@pytest.mark.parametrize("page_field", ["victim_logical_page_id", "logical_page_id"])
def test_s1_live_expected_old_is_rechecked(s1_ledger, boundary, page_field):
    ledger = s1_ledger(slots=1)
    spec = _s1_spec()
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    ledger.set_plan(ticket, plans)
    ledger.mark_armed(ticket)
    batch = ledger.reserve(ticket) if boundary == "mark_started" else None
    page = getattr(plans[0].remaps[-1], page_field)
    original = spec.table_cpu[0, page].item()
    spec.table_cpu[0, page] = 99
    before = _s1_snapshot(ledger)
    task_before = ledger.task_state(ticket)
    with pytest.raises(RuntimeError, match="live expected-old mapping mismatch"):
        getattr(ledger, boundary)(ticket)
    assert _s1_snapshot(ledger) == before
    assert ledger.task_state(ticket) == task_before
    spec.table_cpu[0, page] = original
    if batch is None:
        batch = ledger.reserve(ticket)
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("first_action", ["plan", "arm"])
def test_s1_plan_ready_and_armed_are_independent(s1_ledger, first_action):
    ledger = s1_ledger()
    spec = _s1_spec()
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    assert not ledger.task_state(ticket)["plan_ready"]
    assert not ledger.task_state(ticket)["armed"]
    if first_action == "plan":
        ledger.set_plan(ticket, plans)
    else:
        ledger.mark_armed(ticket)
    state = ledger.task_state(ticket)
    assert state["plan_ready"] == (first_action == "plan")
    assert state["armed"] == (first_action == "arm")
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="ready, armed, unreserved"):
        ledger.reserve(ticket)
    assert _s1_snapshot(ledger) == before
    if first_action == "plan":
        ledger.mark_armed(ticket)
    else:
        ledger.set_plan(ticket, plans)
    batch = ledger.reserve(ticket)
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("completions", [1, 2])
def test_s1_execution_and_completion_capacity_are_separate(s1_ledger, completions):
    ledger = s1_ledger(slots=1, tasks=1, completions=completions)
    first, batch = _s1_reserve(ledger, _s1_spec(pages=1))
    ledger.mark_started(first)
    ledger.mark_host_enqueued(first)
    next_spec = _s1_spec(layer=LAYER_B, request="next", pages=1)
    before = _s1_snapshot(ledger)
    denial = "replay_required" if completions == 1 else "task_capacity"
    assert ledger.try_submit(next_spec).status == denial
    assert _s1_snapshot(ledger) == before
    assert before["metrics"]["transient_fallbacks"] == 0

    ledger.mark_gpu_retired(first)
    ledger.mark_inputs_retired(first)
    state = ledger.snapshot()
    assert state.execution_slots == 0
    assert state.metrics["pending"] == 1
    assert state.has_inflight and state.unreplayed_records == 1
    if completions == 1:
        before = _s1_snapshot(ledger)
        assert ledger.try_submit(next_spec).status == "replay_required"
        assert _s1_snapshot(ledger) == before
        _s1_ack(ledger, batch)
        assert ledger.results()[0].terminal
        assert ledger.snapshot().has_inflight
        assert ledger.try_submit(next_spec).status == "replay_required"
        _s1_replay_all(ledger)
        following = _s1_submit(ledger, next_spec)
    else:
        following = _s1_submit(ledger, next_spec)
        assert not ledger.task_state(first)["ack"]
        _s1_ack(ledger, batch)
    assert following.sequence == first.sequence + 1
    assert ledger.snapshot().execution_slots == 1
    ledger.cancel(following)
    ledger.mark_inputs_retired(following)
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "events",
    [
        "ahgi",
        "ahig",
        "aghi",
        "agih",
        "aihg",
        "aigh",
        "hagi",
        "haig",
        "hgai",
        "hgia",
        "hiag",
        "higa",
        "gahi",
        "gaih",
        "ghai",
        "ghia",
        "giah",
        "giha",
        "iahg",
        "iagh",
        "ihag",
        "ihga",
        "igah",
        "igha",
    ],
)
def test_s1_ack_host_gpu_inputs_retire_independently(s1_ledger, events):
    ledger = s1_ledger(slots=1, tasks=1, completions=1)
    ticket, batch = _s1_reserve(ledger, _s1_spec(pages=1))
    ledger.mark_started(ticket)
    actions = {
        "a": lambda: _s1_ack(ledger, batch),
        "h": lambda: ledger.mark_host_enqueued(ticket),
        "g": lambda: ledger.mark_gpu_retired(ticket),
        "i": lambda: ledger.mark_inputs_retired(ticket),
    }
    done = set()
    for event in events:
        actions[event]()
        done.add(event)
        state = ledger.snapshot()
        task = ledger.task_state(ticket)
        released = set("ahg") <= done
        execution_done = set("hgi") <= done
        assert task["ack"] == ("a" in done)
        assert task["host_enqueued"] == ("h" in done)
        assert task["gpu_retired"] == ("g" in done)
        assert task["inputs_retired"] == ("i" in done)
        assert task["resources_released"] == released
        assert task["terminal"] == (released and execution_done)
        assert state.free_scratch_slots == int(released)
        assert state.metrics["pending"] == int(not released)
        assert state.metrics["committed"] == int(released)
        assert state.execution_slots == int(not execution_done)
        assert state.unreplayed_records == int("h" in done)
        assert bool(state.descriptors) == (not released)
        assert bool(state.pins) == (not released)
        assert state.has_inflight
    assert ledger.results()[0].terminal
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


def test_s1_results_follow_publication_not_ticket_order(s1_ledger):
    ledger = s1_ledger(slots=2)
    first_spec = _s1_spec(request="first", pages=1)
    first = _s1_submit(ledger, first_spec)
    ledger.set_plan(first, _s1_plan(first_spec, ledger, first))
    second_spec = _s1_spec(layer=LAYER_B, request="second", pages=1)
    second, second_batch = _s1_reserve(ledger, second_spec)
    assert first.sequence < second.sequence
    assert not ledger.task_state(first)["armed"]
    _s1_enqueue(ledger, second)
    published = ledger.results()
    assert len(published) == 1
    assert published[0].ticket.sequence == second.sequence
    ledger.confirm_result(published[0].order, 1, 1)

    ledger.mark_armed(first)
    first_batch = ledger.reserve(first)
    _s1_enqueue(ledger, first)
    published = ledger.results()
    assert [result.ticket.sequence for result in published] == [
        second.sequence,
        first.sequence,
    ]
    assert published[0].order < published[1].order
    assert not published[0].terminal
    ledger.confirm_result(published[1].order, 1, 1)
    _s1_ack(ledger, first_batch)
    _s1_ack(ledger, second_batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


def test_s1_replay_cursors_are_separate_monotonic_and_prefix_ordered(s1_ledger):
    ledger = s1_ledger(slots=4)
    first, first_batch = _s1_reserve(ledger, _s1_spec(request="first"))
    _s1_enqueue(ledger, first)
    second_spec = _s1_spec(layer=LAYER_B, request="second")
    second, second_batch = _s1_reserve(ledger, second_spec)
    _s1_enqueue(ledger, second)
    first_result, second_result = ledger.results()
    first_order, second_order = first_result.order, second_result.order
    ledger.confirm_result(first_order, 1, 0)
    current = ledger.results()[0]
    assert (current.request_applied, current.archive_applied) == (1, 0)
    assert (first_result.request_applied, first_result.archive_applied) == (0, 0)
    for request, archive in [(0, 0), (1, 2), (3, 0), (1, -1), (-1, 0)]:
        with pytest.raises(RuntimeError, match="invalid completion replay cursor"):
            ledger.confirm_result(first_order, request, archive)
        current = ledger.results()[0]
        assert (current.request_applied, current.archive_applied) == (1, 0)
    ledger.confirm_result(first_order, 2, 1)
    with pytest.raises(RuntimeError, match="invalid completion replay cursor"):
        ledger.confirm_result(first_order, 2, 0)
    with pytest.raises(RuntimeError, match="published prefix"):
        ledger.confirm_result(second_order, 2, 2)
    assert ledger.results()[1].request_applied == 0
    assert ledger.results()[1].archive_applied == 0
    ledger.confirm_result(first_order, 2, 2)
    assert not ledger.task_state(first)["ack"]
    ledger.confirm_result(second_order, 2, 2)
    assert ledger.results()[1].archive_applied == 2
    with pytest.raises(RuntimeError, match="terminal completion is not ready"):
        ledger.confirm_result(first_order, 2, 2, terminal_consumed=True)
    assert len(ledger.results()) == 2
    _s1_ack(ledger, second_batch)
    _s1_ack(ledger, first_batch)
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


def test_s1_stale_unready_foreign_and_duplicate_acks_have_no_side_effects(
    s1_ledger,
):
    ledger = s1_ledger(slots=1)
    first, first_batch = _s1_reserve(ledger, _s1_spec(request="first", pages=1))
    _s1_enqueue(ledger, first)
    slot, sequence = first_batch.descriptor_slot, first_batch.writeback_seq
    before = _s1_snapshot(ledger)
    cases = [
        (ledger.incarnation + 1, slot, sequence, 0, sequence),
        (ledger.incarnation + 1, -1, sequence, 0, sequence),
        (ledger.incarnation, slot, sequence, 1, sequence),
        (ledger.incarnation, slot, sequence, 0, sequence - 1),
        (ledger.incarnation, slot, sequence + 1, 0, sequence + 1),
    ]
    for args in cases:
        assert not ledger.observe_ack(*args)
        assert _s1_snapshot(ledger) == before
        assert not ledger.task_state(first)["ack"]
    _s1_ack(ledger, first_batch)
    before = _s1_snapshot(ledger)
    assert not ledger.observe_ack(ledger.incarnation, slot, sequence, 0, sequence)
    assert _s1_snapshot(ledger) == before

    second, second_batch = _s1_reserve(ledger, _s1_spec(request="second", pages=1))
    assert second_batch.descriptor_slot == slot
    assert second_batch.writeback_seq > sequence
    before = _s1_snapshot(ledger)
    assert not ledger.observe_ack(ledger.incarnation, slot, sequence, 0, sequence)
    assert _s1_snapshot(ledger) == before
    assert not ledger.task_state(second)["ack"]
    assert not ledger.observe_ack(
        ledger.incarnation,
        slot,
        second_batch.writeback_seq,
        0,
        second_batch.writeback_seq,
    )
    assert _s1_snapshot(ledger) == before
    ledger.mark_started(second)
    _s1_ack(ledger, second_batch)
    before = _s1_snapshot(ledger)
    ledger.observe_ack(
        ledger.incarnation,
        slot,
        second_batch.writeback_seq,
        0,
        second_batch.writeback_seq,
    )
    assert _s1_snapshot(ledger) == before
    assert ledger.task_state(second)["ack"]
    assert before["metrics"]["committed"] == 1
    assert before["metrics"]["pending"] == 1
    ledger.mark_host_enqueued(second)
    ledger.mark_inputs_retired(second)
    ledger.mark_gpu_retired(second)
    _s1_replay_all(ledger)
    assert ledger.snapshot().metrics["committed"] == 2
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("fault", ["future_sequence", "remote_fault"])
def test_s1_ack_fault_latches_and_keeps_resources(s1_ledger, fault):
    ledger = s1_ledger(slots=1)
    ticket, batch = _s1_reserve(ledger, _s1_spec(pages=1))
    _s1_enqueue(ledger, ticket)
    before = _s1_snapshot(ledger)
    sequence = batch.writeback_seq
    completion = sequence + int(fault == "future_sequence")
    code = int(fault == "remote_fault")
    with pytest.raises(RuntimeError, match="ACK mismatch or fault"):
        ledger.observe_ack(
            ledger.incarnation,
            batch.descriptor_slot,
            sequence,
            0,
            completion,
            fault_code=code,
            fault_detail=17,
        )
    failed = _s1_snapshot(ledger)
    assert failed["failure"]
    assert failed["metrics"] == before["metrics"]
    assert failed["descriptors"] == before["descriptors"]
    assert failed["pins"] == before["pins"]
    assert failed["free_scratch_slots"] == 0
    assert not ledger.task_state(ticket)["ack"]
    assert not ledger.results()[0].terminal
    with pytest.raises(RuntimeError, match="ACK mismatch or fault"):
        ledger.try_submit(_s1_spec(layer=LAYER_B, request="next", pages=1))
    assert not ledger.observe_ack(
        ledger.incarnation,
        batch.descriptor_slot,
        sequence,
        0,
        sequence,
    )
    ledger.mark_inputs_retired(ticket)
    ledger.mark_gpu_retired(ticket)
    assert _s1_snapshot(ledger) == failed
    with pytest.raises(RuntimeError, match="in-flight work or replay"):
        ledger.close(remote_stopped=True)
    assert _s1_snapshot(ledger) == failed


@pytest.mark.parametrize(
    "field,value",
    [("request_generations", [3]), ("producer_ids", [102])],
)
def test_s1_identity_change_waits_for_old_record_consumption(s1_ledger, field, value):
    ledger = s1_ledger()
    first, batch = _s1_reserve(ledger, _s1_spec(pages=1))
    _s1_enqueue(ledger, first)
    _s1_ack(ledger, batch)
    assert ledger.results()[0].terminal
    assert ledger.snapshot().execution_slots == 0
    assert ledger.snapshot().metrics["pending"] == 0
    next_spec = _s1_spec(layer=LAYER_B, pages=1)
    setattr(next_spec, field, value)
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="identity changed while writeback"):
        ledger.try_submit(next_spec)
    assert _s1_snapshot(ledger) == before
    _s1_replay_all(ledger)
    following = _s1_submit(ledger, next_spec)
    assert following.sequence == first.sequence + 1
    ledger.cancel(following)
    ledger.mark_inputs_retired(following)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("phase", ["submitted", "planned", "armed", "reserved"])
def test_s1_cancel_keeps_resources_until_inputs_retire(s1_ledger, phase):
    ledger = s1_ledger(slots=1, tasks=1, completions=1)
    spec = _s1_spec()
    spec.warm_pins = [[0]]
    ticket = _s1_submit(ledger, spec)
    if phase != "submitted":
        ledger.set_plan(ticket, _s1_plan(spec, ledger, ticket))
    if phase in ("armed", "reserved"):
        ledger.mark_armed(ticket)
    if phase == "reserved":
        batch = ledger.reserve(ticket)
        assert len(batch.remaps) == 1
    before = _s1_snapshot(ledger)
    ledger.cancel(ticket)
    result = ledger.results()[0]
    assert result.cancelled and not result.terminal
    state = ledger.snapshot()
    assert state.has_inflight and state.execution_slots == 1
    after = _s1_snapshot(ledger)
    for field in ("metrics", "descriptors", "pins", "free_scratch_slots"):
        assert after[field] == before[field]
    assert ("req", 2, LAYER_A, 0, 0) in state.pins
    cancelled = _s1_snapshot(ledger)
    ledger.cancel(ticket)
    assert _s1_snapshot(ledger) == cancelled
    assert ledger.results()[0].order == result.order
    ledger.confirm_result(result.order, 0, 0)
    with pytest.raises(RuntimeError, match="terminal completion is not ready"):
        ledger.confirm_result(result.order, 0, 0, terminal_consumed=True)
    assert ledger.snapshot().has_inflight
    ledger.mark_inputs_retired(ticket)
    state = ledger.snapshot()
    assert state.free_scratch_slots == 1
    assert state.execution_slots == 0 and state.metrics["pending"] == 0
    assert state.metrics["committed"] == 0
    assert not state.descriptors and not state.pins
    assert ledger.results()[0].terminal
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("ready", [False, True])
def test_s1_close_requires_verified_remote_stop(s1_ledger, ready):
    ledger = s1_ledger(ready=ready)
    before = _s1_snapshot(ledger)
    assert before["ready"] == ready
    with pytest.raises(RuntimeError, match="requires verified remote stop"):
        ledger.close()
    assert _s1_snapshot(ledger) == before
    with pytest.raises(RuntimeError, match="closed to submissions"):
        ledger.try_submit(_s1_spec())
    ledger.close(remote_stopped=True)
    state = ledger.snapshot()
    assert state.closed and not state.ready
    ledger.close()


@pytest.mark.parametrize("remote_stopped", [False, True])
def test_s1_failed_close_keeps_inflight_resources_alive(s1_ledger, remote_stopped):
    ledger = s1_ledger(slots=1)
    ticket, batch = _s1_reserve(ledger, _s1_spec(pages=1))
    _s1_enqueue(ledger, ticket)
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="in-flight work or replay"):
        ledger.close(remote_stopped=remote_stopped)
    assert _s1_snapshot(ledger) == before
    assert ledger.snapshot().ready and not ledger.snapshot().closed
    _s1_ack(ledger, batch)
    with pytest.raises(RuntimeError, match="in-flight work or replay"):
        ledger.close(remote_stopped=True)
    assert ledger.snapshot().has_inflight
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)
    assert ledger.snapshot().closed


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("slots,entries", [(1, 32), (3, 32), (4, 2), (4, 32)])
def test_s1_multi_request_batch_preserves_identity_and_partial_order(
    s1_ledger,
    compact,
    slots,
    entries,
):
    ledger = s1_ledger(slots=slots, entries=entries)
    spec = _s1_multi_spec(compact=compact)
    original = spec.table_cpu.clone()
    ticket = _s1_submit(ledger, spec)
    assert ledger.block_rows(ticket) == [[2, 3, -1, -1, -1], [0, 1, -1, -1], []]
    plans = [
        _s1_replace_plan(plan, access_step=11 + 3 * i)
        for i, plan in enumerate(_s1_plan(spec, ledger, ticket))
    ]
    planned = [
        (i, plan, remap) for i, plan in enumerate(plans) for remap in plan.remaps
    ]
    assert len(planned) == 4
    assert [remap.compact_slot for _, _, remap in planned] == [0, 1, 3, 4]
    assert [plan.fallback for plan in plans] == [[4], [], []]
    absolute_sources = [6, 4, 3, 2]
    ledger.set_plan(ticket, plans, [] if compact else absolute_sources)
    ledger.mark_armed(ticket)
    batch = ledger.reserve(ticket)
    accepted = min(slots, entries, len(planned))
    expected = planned[:accepted]
    assert [_remap_tuple(remap) for remap in batch.remaps] == [
        _remap_tuple(remap) for _, _, remap in expected
    ]
    expected_sources = [2, 3, 5, 6] if compact else absolute_sources
    assert batch.source_slots == expected_sources[:accepted]
    assert batch.scratch_slots == list(range(accepted))
    assert batch.row_indices == [spec.row_indices[i] for i, _, _ in expected]
    assert batch.access_steps == [plan.access_step for _, plan, _ in expected]
    assert batch.layer_index == 3 and batch.required_fetch_seq == 73
    assert [tuple(entry) for entry in batch.entries] == [
        (
            spec.producer_ids[i],
            spec.request_generations[i],
            remap.victim_logical_page_id,
            remap.logical_page_id,
            scratch,
        )
        for scratch, (i, _, remap) in enumerate(expected)
    ]
    for i, (plan, result) in enumerate(zip(plans, batch.results)):
        assert result.request_id == spec.request_ids[i]
        assert result.request_generation == spec.request_generations[i]
        assert result.row_index == spec.row_indices[i]
        assert result.row_length == spec.row_lens[i]
        assert result.access_step == plan.access_step
        assert [_remap_tuple(remap) for remap in result.remaps] == [
            _remap_tuple(remap) for index, _, remap in expected if index == i
        ]
        rejected = [
            remap.logical_page_id
            for index, _, remap in planned[accepted:]
            if index == i
        ]
        assert result.fallback == plan.fallback + rejected
    assert ledger.snapshot().pending_request_ids == set(spec.request_ids)
    assert ledger.snapshot().metrics["pending"] == accepted
    torch.testing.assert_close(spec.table_cpu, original)
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    assert ledger.snapshot().metrics["committed"] == accepted
    assert not ledger.snapshot().has_inflight
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("request_id", "other"),
        ("request_generation", 6),
        ("row_index", 0),
        ("row_length", 1),
    ],
)
def test_s1_last_empty_request_is_validated_before_partial_batch(
    s1_ledger,
    field,
    value,
):
    ledger = s1_ledger(slots=1, entries=1)
    spec = _s1_multi_spec()
    ticket = _s1_submit(ledger, spec)
    plans = _s1_plan(spec, ledger, ticket)
    assert not plans[-1].remaps
    bad = plans[:-1] + [_s1_replace_plan(plans[-1], **{field: value})]
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="plan identity, generation or row"):
        ledger.set_plan(ticket, bad)
    assert _s1_snapshot(ledger) == before
    assert not ledger.task_state(ticket)["plan_ready"]
    ledger.set_plan(ticket, plans)
    ledger.mark_armed(ticket)
    batch = ledger.reserve(ticket)
    assert batch.writeback_seq == 1 and len(batch.remaps) == 1
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize(
    "invalid",
    ["table_dtype", "table_rank", "table_stride", "source_dtype", "cache_width"],
)
def test_s1_invalid_tensor_geometry_is_rejected_without_ticket(s1_ledger, invalid):
    ledger = s1_ledger()
    spec = _s1_multi_spec()
    if invalid == "table_dtype":
        spec.table_cpu = spec.table_cpu.to(torch.int64)
    elif invalid == "table_rank":
        spec.table_cpu = spec.table_cpu.flatten()
    elif invalid == "table_stride":
        spec.table_cpu = spec.table_cpu[:1].expand(3, -1)
    elif invalid == "source_dtype":
        spec.source_cache = spec.source_cache.to(torch.float32)
    else:
        spec.persistent_cache = spec.persistent_cache[:, :, :3]
    before = _s1_snapshot(ledger)
    with pytest.raises(RuntimeError, match="writeback table|cache geometry"):
        ledger.try_submit(spec)
    assert _s1_snapshot(ledger) == before
    ticket = _s1_submit(ledger, _s1_multi_spec())
    assert ticket.sequence == 1
    ledger.cancel(ticket)
    ledger.mark_inputs_retired(ticket)
    _s1_replay_all(ledger)
    ledger.close(remote_stopped=True)


def test_s1_snapshot_plan_matches_single_touch_python_oracle(s1_ledger):
    ledger = s1_ledger(slots=1)
    spec = _s1_spec(pages=3)
    spec.warm_pins = [[1]]
    ticket = _s1_submit(ledger, spec)
    rows = ledger.block_rows(ticket)
    pins = ledger.planning_pins(ticket)
    cpp_lru = CPP.WorkerLru(protected_sink_pages=0)
    py_lru = WorkerKVLRU(protected_sink_pages=0)
    kwargs = dict(
        request_id="req",
        request_generation=2,
        layer_name=LAYER_A,
        group_idx=0,
    )
    py_lru.sync_row(
        **kwargs,
        block_row=rows[0],
        prompt_len=12,
        tokens_per_page=2,
        access_step=5,
    )
    py_lru.touch(**kwargs, logical_page_ids=[0], access_step=5)
    expected_remaps, expected_fallback = py_lru.plan(
        **kwargs,
        miss_page_ids=[3, 4, 5],
        selected_page_ids=[0],
        access_step=5,
        pinned_page_ids=pins[0],
    )
    planned = cpp_lru.admit_plan(
        layer_name=LAYER_A,
        group_idx=0,
        request_ids=["req"],
        request_generations=[2],
        prompt_lens=[12],
        access_steps=[5],
        block_rows=rows,
        selected_by_req=[[0]],
        miss_by_req=[[3, 4, 5]],
        tokens_per_page=2,
        pinned_by_req=pins,
    )[0]
    assert [_remap_tuple(remap) for remap in planned.remaps] == [
        _remap_tuple(remap) for remap in expected_remaps
    ]
    assert planned.fallback == expected_fallback
    expected_state = _py_state_dump(py_lru, "req", 2, LAYER_A)
    assert _cpp_state_dump(cpp_lru, "req", 2, LAYER_A) == expected_state
    assert expected_state["frequency"][0] == 1
    plan = _s1_replace_plan(planned, row_index=0, row_length=6)
    ledger.set_plan(ticket, [plan])
    ledger.mark_armed(ticket)
    batch = ledger.reserve(ticket)
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    assert _cpp_state_dump(cpp_lru, "req", 2, LAYER_A) == expected_state
    ledger.close(remote_stopped=True)


@pytest.mark.parametrize("entries", [299, 300])
def test_s1_one_layer_descriptor_reserves_hundreds_of_remaps(s1_ledger, entries):
    ledger = s1_ledger(slots=300, entries=entries)
    ticket, batch = _s1_reserve(ledger, _s1_spec(pages=300))
    assert len(batch.remaps) == len(batch.entries) == entries
    assert batch.scratch_slots == list(range(entries))
    assert len(batch.results[0].fallback) == 300 - entries
    metrics = ledger.snapshot().metrics
    assert metrics["descriptor_fallbacks"] == 300 - entries
    assert metrics["transient_fallbacks"] == 0
    _s1_enqueue(ledger, ticket)
    _s1_ack(ledger, batch)
    _s1_replay_all(ledger)
    assert ledger.snapshot().metrics["committed"] == entries
    ledger.close(remote_stopped=True)


class _S2CudaWords:
    def __init__(self):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.driver.cuStreamWaitValue32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.driver.cuStreamWriteValue32.argtypes = (
            self.driver.cuStreamWaitValue32.argtypes
        )
        self.driver.cuStreamWriteValue64.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
        ]

    def wait(self, stream, address, value):
        status = self.driver.cuStreamWaitValue32(stream.cuda_stream, address, value, 1)
        assert status == 0, f"cuStreamWaitValue32 failed: {status}"

    def write(self, stream, address, value, bits=32):
        function = getattr(self.driver, f"cuStreamWriteValue{bits}")
        status = function(stream.cuda_stream, address, value, 0)
        assert status == 0, f"cuStreamWriteValue{bits} failed: {status}"


def _s2_cache(pages, byte_stride, seed):
    width = 11 + 584 * byte_stride + 17 + seed
    before = torch.full((2 * pages + 2, 3, width), 211, dtype=torch.uint8)
    view = before[1:-1:2, :2, 11 : 11 + 584 * byte_stride : byte_stride]
    view.copy_(
        ((torch.arange(view.numel()).reshape(view.shape) + seed * 17) % 251).to(
            torch.uint8
        )
    )
    storage = before.cuda()
    return (
        storage,
        storage[1:-1:2, :2, 11 : 11 + 584 * byte_stride : byte_stride],
        before,
    )


@pytest.fixture
def s2_native_writeback():
    from types import SimpleNamespace

    if CPP is None or not hasattr(CPP.WritebackWorker, "submit_native"):
        pytest.skip("private S2 WritebackWorker extension not built")
    if not torch.cuda.is_available():
        pytest.skip("S2 writeback requires actual CUDA copies and events")
    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "writeback_descriptor_bytes"):
        pytest.skip("peer-fetch writeback descriptor ABI extension unavailable")
    torch.accelerator.set_device_index(0)
    sessions = []

    def create(
        slots=2,
        capacity=1,
        completions=4,
        entries=32,
        byte_stride=1,
        bind=True,
        descriptor_slots=2,
        fetch_landed_addr=0,
        lru_kwargs=None,
    ):
        scratch_storage, scratch, scratch_before = _s2_cache(slots, byte_stride, 3)
        descriptor_bytes = ext.writeback_descriptor_bytes()
        descriptor_storage = torch.full(
            (128 + descriptor_slots * descriptor_bytes + 128,),
            165,
            dtype=torch.uint8,
            device="cuda",
        )
        descriptors = descriptor_storage[128:-128]
        descriptors.zero_()
        ledger = CPP.WritebackLedger(
            scratch,
            descriptors.data_ptr(),
            descriptor_slots,
            entries,
            task_capacity=capacity,
            completion_capacity=completions,
        )
        ledger.activate(
            {
                LAYER_A: 0,
                LAYER_B: 1,
                **{f"snapshot-{i}": i for i in range(2, descriptor_slots)},
            }
        )
        lru = CPP.WorkerLru(protected_sink_pages=0, **(lru_kwargs or {}))
        worker = CPP.WritebackWorker(
            lru, 0, capacity=capacity, fetch_landed_addr=fetch_landed_addr
        )
        torch.cuda.current_stream().synchronize()
        if bind:
            worker.bind_ledger(ledger, descriptors)
        session = SimpleNamespace(
            worker=worker,
            ledger=ledger,
            lru=lru,
            words=_S2CudaWords(),
            scratch=scratch,
            scratch_storage=scratch_storage,
            expected_scratch=scratch_before.clone(),
            byte_stride=byte_stride,
            descriptors=descriptors,
            descriptor_storage=descriptor_storage,
            descriptor_bytes=descriptor_bytes,
            expected_descriptor=bytearray(descriptor_storage.cpu().tolist()),
            cases=[],
            acknowledgements=[],
            gates=[],
            expected_close_error=None,
        )
        sessions.append(session)
        return session

    try:
        yield create
    finally:
        for session in reversed(sessions):
            # Teardown must never block unboundedly: on a failed test the
            # executor may never publish, and cudaStreamSynchronize busy-waits.
            # Writes are queued without synchronizing, and progress is observed
            # by polling the target stream instead.
            release = torch.cuda.Stream()
            for gate in session.gates:
                session.words.write(release, gate.data_ptr(), 1)
            session.worker.pause_for_test(False)
            session.worker.pause_host_completion_for_test(False)
            session.worker.pause_gpu_retirement_for_test(False)
            session.worker.pause_status_apply_for_test(False)
            for stream, address in session.acknowledgements:
                # An ACK stream parks on a device word until the executor
                # publishes. Re-arm the release each attempt: an already
                # released ACK stream writes the word back to 0, so a single
                # write can be lost.
                deadline = time.monotonic() + 30.0
                while not stream.query():
                    session.words.write(torch.cuda.Stream(), address, 1)
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "fake producer ACK stream did not retire within 30s; "
                            "the executor never published its descriptor"
                        )
                    time.sleep(0.005)
                stream.synchronize()
            # No external producer exists; all fake ACK streams have retired.
            if session.expected_close_error is None:
                session.worker.close(timeout_s=5, remote_stopped=True)
            else:
                with pytest.raises(RuntimeError, match=session.expected_close_error):
                    session.worker.close(timeout_s=5, remote_stopped=True)


def _s2_case(session, layer=LAYER_A, compact=True):
    from types import SimpleNamespace

    seed = 4 * len(session.cases)
    source_storage, source, source_before = _s2_cache(6, session.byte_stride, seed + 1)
    persistent_storage, persistent, persistent_before = _s2_cache(
        4, session.byte_stride, seed + 2
    )
    cpu_storage = torch.full((6, 12), -901, dtype=torch.int32, pin_memory=True)
    table_cpu = cpu_storage[::2, ::2]
    table_cpu[2, :5] = torch.tensor([0, 1, -1, -1, -1], dtype=torch.int32)
    gpu_storage = cpu_storage.cuda()
    spec = CPP.WritebackTaskSpec()
    spec.layer_name = layer
    spec.request_ids = [f"s2-{len(session.cases)}"]
    spec.request_generations = [7]
    spec.producer_ids = [(1 << 40) + len(session.cases) + 1]
    spec.row_indices = [2]
    spec.row_lens = [5]
    spec.table_cpu = table_cpu
    spec.source_cache = source
    spec.persistent_cache = persistent
    spec.staging_slot_base = 2
    spec.staging_slot_count = 4
    spec.required_fetch_seq = 700
    spec.compact_slots = compact
    oracle = WorkerKVLRU(protected_sink_pages=0)
    identity = dict(request_id=spec.request_ids[0], layer_name=layer, group_idx=0)
    for generation in (6, 7):
        for lru in (session.lru, oracle):
            lru.sync_row(
                **identity,
                request_generation=generation,
                block_row=[0, 1, -1, -1, -1],
                prompt_len=80,
                tokens_per_page=16,
                access_step=1,
            )
    kwargs = dict(
        **identity,
        request_generation=7,
        miss_page_ids=[2, 3],
        selected_page_ids=[],
        access_step=101,
    )
    remaps, fallback = session.lru.plan(**kwargs)
    py_remaps, py_fallback = oracle.plan(**kwargs)
    assert len(remaps) == 2 and not fallback and not py_fallback
    assert [_remap_tuple(r) for r in remaps] == [_remap_tuple(r) for r in py_remaps]
    for index, remap in enumerate(remaps):
        remap.compact_slot = index
    plans = [CPP.AdmitPlanResult(spec.request_ids[0], 7, 101, remaps, [], 2, 5)]
    case = SimpleNamespace(
        session=session,
        spec=spec,
        plans=plans,
        oracle=oracle,
        py_remaps=py_remaps,
        source_slots=[2, 3] if compact else [5, 3],
        source_storage=source_storage,
        source_before=source_before,
        persistent_storage=persistent_storage,
        persistent_before=persistent_before,
        cpu_storage=cpu_storage,
        gpu_storage=gpu_storage,
        table_gpu=gpu_storage[::2, ::2],
        cpu_before=cpu_storage.clone(),
        states_before={
            generation: _cpp_state_dump(
                session.lru, spec.request_ids[0], generation, layer
            )
            for generation in (6, 7)
        },
    )
    session.cases.append(case)
    return case


def _s2_submit(case, stream=None):
    if stream is None:
        stream = torch.cuda.current_stream()
    return case.session.worker.submit_native(
        case.spec,
        case.plans,
        case.table_gpu,
        stream.cuda_stream,
        absolute_source_slots=[] if case.spec.compact_slots else case.source_slots,
    )


def _s2_ack(session, slot, sequence, wait_ready=False, fault=0, ready=0):
    stream = torch.cuda.Stream()
    address = session.descriptors.data_ptr() + slot * session.descriptor_bytes
    if wait_ready:
        session.words.wait(stream, address, 1)
        session.acknowledgements.append((stream, address))
    session.words.write(stream, address + 32, sequence, bits=64)
    session.words.write(stream, address + 40, fault)
    session.words.write(stream, address + 44, 17 if fault else 0)
    session.words.write(stream, address, ready)
    return stream


def _s2_result(session, ticket):
    return next(
        result
        for result in session.ledger.results()
        if result.ticket.sequence == ticket.sequence
    )


def _s2_assert_case(case, accepted=2):
    session, spec = case.session, case.spec
    expected_persistent = case.persistent_before.clone()
    expected_cpu = case.cpu_before.clone()
    stride = session.byte_stride
    source = case.source_before[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    persistent = expected_persistent[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    scratch = session.expected_scratch[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    for index, remap in enumerate(case.plans[0].remaps[:accepted]):
        scratch[index].copy_(persistent[remap.target_block_id])
        persistent[remap.target_block_id].copy_(source[case.source_slots[index]])
        expected_cpu[::2, ::2][2, remap.victim_logical_page_id] = -1
        expected_cpu[::2, ::2][2, remap.logical_page_id] = remap.target_block_id
        case.oracle.commit([case.py_remaps[index]], access_step=101)
    assert torch.equal(case.source_storage.cpu(), case.source_before)
    assert torch.equal(case.persistent_storage.cpu(), expected_persistent)
    assert torch.equal(session.scratch_storage.cpu(), session.expected_scratch)
    assert torch.equal(case.cpu_storage, expected_cpu)
    assert torch.equal(case.gpu_storage.cpu(), expected_cpu)
    for generation in (6, 7):
        assert _cpp_state_dump(
            session.lru,
            spec.request_ids[0],
            generation,
            spec.layer_name,
        ) == _py_state_dump(
            case.oracle, spec.request_ids[0], generation, spec.layer_name
        )


def _s2_assert_descriptor(session, case, batch, acked=False):
    import struct

    if batch.remaps:
        offset = 128 + batch.descriptor_slot * session.descriptor_bytes
        struct.pack_into(
            "<IIIIQQQii",
            session.expected_descriptor,
            offset,
            int(not acked),
            len(batch.remaps),
            batch.layer_index,
            0,
            batch.writeback_seq,
            case.spec.required_fetch_seq,
            batch.writeback_seq if acked else 0,
            0,
            0,
        )
        for index, entry in enumerate(batch.entries):
            struct.pack_into(
                "<QIIIII4x",
                session.expected_descriptor,
                offset + 48 + 32 * index,
                *entry,
                0,
            )
    assert torch.equal(
        session.descriptor_storage.cpu(),
        torch.tensor(list(session.expected_descriptor), dtype=torch.uint8),
    )


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("byte_stride", [1, 2])
def test_s2_tail_job_retires_with_gil_and_without_reap(
    s2_native_writeback,
    compact,
    byte_stride,
):
    session = s2_native_writeback(byte_stride=byte_stride)
    case = _s2_case(session, compact=compact)
    session.worker.pause_for_test(True)
    submission = _s2_submit(case)
    assert submission.status == "accepted"
    ticket = submission.ticket
    state = session.ledger.snapshot()
    assert state.queued_jobs == 1 and state.execution_slots == 1
    assert state.metrics["pending"] == 0 and state.free_scratch_slots == 2
    assert state.pending_request_ids == set(case.spec.request_ids)
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    # Only the native thread can reserve, publish, query ACK and retire here.
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    ack.synchronize()
    state = session.ledger.snapshot()
    assert state.metrics["pending"] == 0 and state.metrics["committed"] == 2
    assert state.free_scratch_slots == 2 and state.execution_slots == 0
    assert state.has_inflight and state.unreplayed_records == 1
    assert not state.descriptors and not state.pins
    batch = _s2_result(session, ticket)
    assert batch.terminal and batch.scratch_slots == [0, 1]
    assert batch.source_slots == case.source_slots
    _s2_assert_case(case)
    _s2_assert_descriptor(session, case, batch, acked=True)
    _s1_replay_all(session.ledger)
    assert not session.ledger.snapshot().has_inflight


def test_s2_capacity_one_ring_reuse_requires_replay_budget(s2_native_writeback):
    session = s2_native_writeback(capacity=1, completions=1)
    for sequence in range(1, 5):
        case = _s2_case(session)
        session.worker.pause_for_test(True)
        submission = _s2_submit(case)
        assert submission.status == "accepted"
        ticket = submission.ticket
        assert ticket.sequence == sequence
        ack = _s2_ack(session, 0, sequence, wait_ready=True)
        session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
        ack.synchronize()
        batch = _s2_result(session, ticket)
        assert batch.writeback_seq == sequence and batch.scratch_slots == [0, 1]
        _s2_assert_case(case)
        _s2_assert_descriptor(session, case, batch, acked=True)
        following = _s2_case(session, layer=LAYER_B)
        before = _s1_snapshot(session.ledger)
        assert _s2_submit(following).status == "replay_required"
        assert _s1_snapshot(session.ledger) == before
        assert before["execution_slots"] == 0 and before["free_scratch_slots"] == 2
        _s1_replay_all(session.ledger)
        assert not session.ledger.snapshot().has_inflight


@pytest.mark.parametrize("limit", ["descriptor", "scratch"])
def test_s2_no_accepted_remaps_preserves_bytes_tables_and_lru(
    s2_native_writeback,
    limit,
):
    session = s2_native_writeback()
    first = _s2_case(session)
    first_ticket = _s2_submit(first).ticket
    session.worker.wait_native(first_ticket, phase="gpu_retired", timeout_s=5)
    first_batch = _s2_result(session, first_ticket)
    _s2_assert_case(first)
    _s2_assert_descriptor(session, first, first_batch)
    second = _s2_case(session, layer=LAYER_A if limit == "descriptor" else LAYER_B)
    second_ticket = _s2_submit(second).ticket
    session.worker.wait_native_holding_gil_for_test(second_ticket, timeout_s=5)
    batch = _s2_result(session, second_ticket)
    assert batch.terminal and not batch.remaps
    assert batch.results[0].fallback == [2, 3]
    assert session.ledger.snapshot().metrics["pending"] == 2
    _s2_assert_case(second, accepted=0)
    _s2_assert_descriptor(session, second, batch)
    _s2_ack(
        session, first_batch.descriptor_slot, first_batch.writeback_seq
    ).synchronize()
    session.worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    _s1_replay_all(session.ledger)


@pytest.mark.parametrize("entries", [1, 32])
def test_s2_partial_reservation_only_copies_accepted_prefix(
    s2_native_writeback,
    entries,
):
    session = s2_native_writeback(slots=1, entries=entries)
    case = _s2_case(session)
    ticket = _s2_submit(case).ticket
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, ticket)
    assert len(batch.remaps) == 1 and batch.scratch_slots == [0]
    assert batch.results[0].fallback == [3]
    _s2_assert_case(case, accepted=1)
    _s2_assert_descriptor(session, case, batch)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    assert session.ledger.snapshot().metrics["committed"] == 1
    _s1_replay_all(session.ledger)


@pytest.mark.parametrize("entries", [300, None])
def test_s2_one_layer_descriptor_carries_hundreds_of_entries(
    s2_native_writeback, entries
):
    from types import SimpleNamespace

    n = CPP.writeback_max_entries() if entries is None else entries
    # n resident pages, n swappable misses, and the protected last prompt page.
    width = 2 * n + 1
    session = s2_native_writeback(slots=n, entries=n)
    source_storage, source, source_before = _s2_cache(n, 1, 11)
    persistent_storage, persistent, persistent_before = _s2_cache(n, 1, 12)
    cpu_storage = torch.full((2, 2 * width), -901, dtype=torch.int32, pin_memory=True)
    table_cpu = cpu_storage[::2, ::2]
    table_cpu[0] = torch.tensor(list(range(n)) + [-1] * (n + 1), dtype=torch.int32)
    gpu_storage = cpu_storage.cuda()
    spec = CPP.WritebackTaskSpec()
    spec.layer_name = LAYER_A
    spec.request_ids = ["s2-wide"]
    spec.request_generations = [7]
    spec.producer_ids = [(1 << 40) + 1]
    spec.row_indices = [0]
    spec.row_lens = [width]
    spec.table_cpu = table_cpu
    spec.source_cache = source
    spec.persistent_cache = persistent
    spec.staging_slot_base = 0
    spec.staging_slot_count = n
    spec.required_fetch_seq = 700
    spec.compact_slots = True
    oracle = WorkerKVLRU(protected_sink_pages=0)
    identity = dict(request_id="s2-wide", layer_name=LAYER_A, group_idx=0)
    for lru in (session.lru, oracle):
        lru.sync_row(
            **identity,
            request_generation=7,
            block_row=table_cpu[0].tolist(),
            prompt_len=width * 16,
            tokens_per_page=16,
            access_step=1,
        )
    kwargs = dict(
        **identity,
        request_generation=7,
        miss_page_ids=list(range(n, 2 * n)),
        selected_page_ids=[],
        access_step=101,
    )
    remaps, fallback = session.lru.plan(**kwargs)
    py_remaps, py_fallback = oracle.plan(**kwargs)
    assert len(remaps) == n and not fallback and not py_fallback
    assert [_remap_tuple(r) for r in remaps] == [_remap_tuple(r) for r in py_remaps]
    for index, remap in enumerate(remaps):
        remap.compact_slot = index
    plans = [CPP.AdmitPlanResult("s2-wide", 7, 101, remaps, [], 0, width)]
    case = SimpleNamespace(session=session, spec=spec)

    ticket = session.worker.submit_native(
        spec, plans, gpu_storage[::2, ::2], torch.cuda.current_stream().cuda_stream
    ).ticket
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=30)
    batch = _s2_result(session, ticket)
    assert len(batch.remaps) == len(batch.entries) == n
    assert batch.scratch_slots == batch.source_slots == list(range(n))
    assert not batch.results[0].fallback
    assert session.ledger.snapshot().metrics["descriptor_fallbacks"] == 0

    expected_persistent = persistent_before.clone()
    expected_cpu = cpu_storage.clone()
    view = slice(1, -1, 2), slice(0, 2), slice(11, 11 + 584)
    staged = source_before[view]
    resident = expected_persistent[view]
    backup = session.expected_scratch[view]
    for index, remap in enumerate(remaps):
        backup[index].copy_(resident[remap.target_block_id])
        resident[remap.target_block_id].copy_(staged[index])
        expected_cpu[::2, ::2][0, remap.victim_logical_page_id] = -1
        expected_cpu[::2, ::2][0, remap.logical_page_id] = remap.target_block_id
    assert torch.equal(source_storage.cpu(), source_before)
    assert torch.equal(persistent_storage.cpu(), expected_persistent)
    assert torch.equal(session.scratch_storage.cpu(), session.expected_scratch)
    assert torch.equal(cpu_storage, expected_cpu)
    assert torch.equal(gpu_storage.cpu(), expected_cpu)
    _s2_assert_descriptor(session, case, batch)

    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    assert session.ledger.snapshot().metrics["committed"] == n
    oracle.commit(py_remaps, access_step=101)
    assert _cpp_state_dump(session.lru, "s2-wide", 7, LAYER_A) == _py_state_dump(
        oracle, "s2-wide", 7, LAYER_A
    )
    _s1_replay_all(session.ledger)


def test_s2_combined_retirement_preserves_input_and_ack_ownership(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    case = _s2_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    session.words.wait(inputs, gate.data_ptr(), 1)
    ticket = _s2_submit(case, inputs).ticket
    try:
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_staging_both_readers_done(ticket, timeout_s=0.02)
        state = session.ledger.task_state(ticket)
        assert not state["inputs_retired"] and not state["resources_released"]
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    session.worker.wait_staging_both_readers_done(ticket, timeout_s=5)
    state = session.ledger.task_state(ticket)
    assert state["inputs_retired"] and state["gpu_retired"]
    assert not state["ack"] and not state["resources_released"]
    _s2_assert_case(case)
    batch = _s2_result(session, ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native(ticket, phase="terminal", timeout_s=5)
    _s1_replay_all(session.ledger)


def test_s2_staging_reuse_orders_the_claiming_stream(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    if not hasattr(session.worker, "order_staging_reuse_on_stream"):
        pytest.skip("extension predates stream-ordered staging reuse")
    case = _s2_case(session)
    marker = torch.zeros(1, dtype=torch.int32, device="cuda")
    inputs, claim = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    claim.wait_stream(torch.cuda.current_stream())
    # Hold the copies (ordered behind inputs_ready) back on the device.
    with torch.cuda.stream(inputs):
        torch.cuda._sleep(2_000_000_000)
    ticket = _s2_submit(case, inputs).ticket
    # The copies are enqueued but not run: the host returns, the claiming
    # stream waits.
    assert session.worker.order_staging_reuse_on_stream(
        ticket, claim.cuda_stream, timeout_s=5
    )
    state = session.ledger.task_state(ticket)
    assert state["host_enqueued"] and state["staging_fenced"]
    assert not state["gpu_retired"]
    with torch.cuda.stream(claim):
        marker.fill_(1)
    assert not claim.query()
    claim.synchronize()
    assert inputs.query()
    assert marker.item() == 1
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    assert session.worker.order_staging_reuse_on_stream(
        ticket, claim.cuda_stream, timeout_s=5
    )
    _s2_assert_case(case)
    batch = _s2_result(session, ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native(ticket, phase="terminal", timeout_s=5)
    _s1_replay_all(session.ledger)


def test_s2_staging_reuse_leaves_a_cancelled_task_to_the_host(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    if not hasattr(session.worker, "order_staging_reuse_on_stream"):
        pytest.skip("extension predates stream-ordered staging reuse")
    case = _s2_case(session)
    session.worker.pause_for_test(True)
    ticket = _s2_submit(case).ticket
    session.worker.cancel_native(ticket)
    claim = torch.cuda.Stream()
    assert not session.worker.order_staging_reuse_on_stream(
        ticket, claim.cuda_stream, timeout_s=5
    )
    assert not session.ledger.task_state(ticket)["staging_fenced"]
    session.worker.pause_for_test(False)
    session.worker.wait_staging_both_readers_done(ticket, timeout_s=5)
    session.worker.wait_native(ticket, phase="terminal", timeout_s=5)
    _s2_assert_case(case, accepted=0)
    _s1_replay_all(session.ledger)


def test_s2_combined_retirement_cancel_keeps_inputs_until_event(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    case = _s2_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    session.worker.pause_for_test(True)
    session.words.wait(inputs, gate.data_ptr(), 1)
    ticket = _s2_submit(case, inputs).ticket
    session.worker.cancel_native(ticket)
    try:
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_staging_both_readers_done(ticket, timeout_s=0.02)
        assert not session.ledger.task_state(ticket)["inputs_retired"]
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
        session.worker.pause_for_test(False)
    session.worker.wait_staging_both_readers_done(ticket, timeout_s=5)
    state = session.ledger.task_state(ticket)
    assert state["cancelled"] and state["inputs_retired"]
    session.worker.wait_native(ticket, phase="terminal", timeout_s=5)
    _s2_assert_case(case, accepted=0)
    _s1_replay_all(session.ledger)


def test_s2_cancel_paused_queue_waits_for_real_input_event(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    case = _s2_case(session)
    following = _s2_case(session, layer=LAYER_B)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    inputs_ready = torch.cuda.Event()
    session.worker.pause_for_test(True)
    session.words.wait(inputs, gate.data_ptr(), 1)
    inputs_ready.record(inputs)
    ticket = _s2_submit(case, inputs).ticket
    try:
        session.worker.cancel_native(ticket)
        result = _s2_result(session, ticket)
        assert result.cancelled and not result.terminal
        assert not inputs_ready.query()
        state = session.ledger.task_state(ticket)
        assert not state["reserved"] and not state["inputs_retired"]
        snapshot = session.ledger.snapshot()
        assert snapshot.execution_slots == 1 and snapshot.metrics["pending"] == 0
        assert snapshot.free_scratch_slots == 2
        assert _s2_submit(following).status == "task_capacity"
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_native(ticket, phase="terminal", timeout_s=0.02)
        assert not inputs_ready.query()
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    assert inputs_ready.query()
    assert _s2_result(session, ticket).terminal
    _s2_assert_case(case, accepted=0)
    assert session.ledger.snapshot().metrics["committed"] == 0
    _s1_replay_all(session.ledger)
    assert not session.ledger.snapshot().has_inflight


def test_s2_bounded_wait_metrics_count_only_calls_that_blocked(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    case = _s2_case(session)
    assert session.ledger.snapshot().metrics["bounded_wait_count"] == 0
    assert session.ledger.snapshot().metrics["bounded_wait_time_ns"] == 0
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    session.words.wait(inputs, gate.data_ptr(), 1)
    ticket = _s2_submit(case, inputs).ticket
    try:
        # Blocks until the executor enqueues: one wait, non-zero duration.
        session.worker.wait_native(ticket, phase="host_enqueued", timeout_s=5)
        blocked = session.ledger.snapshot().metrics
        assert blocked["bounded_wait_count"] == 1
        assert blocked["bounded_wait_time_ns"] > 0
        # The phase is already reached, so this is not a wait at all.
        session.worker.wait_native(ticket, phase="host_enqueued", timeout_s=5)
        again = session.ledger.snapshot().metrics
        assert again["bounded_wait_count"] == 1
        assert again["bounded_wait_time_ns"] == blocked["bounded_wait_time_ns"]
        # A wait that has to block is counted even when it then times out.
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=0.02)
        timed_out = session.ledger.snapshot().metrics
        assert timed_out["bounded_wait_count"] == 2
        assert timed_out["bounded_wait_time_ns"] > blocked["bounded_wait_time_ns"]
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    final = session.ledger.snapshot().metrics
    assert final["bounded_wait_count"] == 3
    assert final["bounded_wait_time_ns"] > timed_out["bounded_wait_time_ns"]
    # The reference coordinator's five units plus the native-only count of
    # swaps refused for descriptor capacity.
    assert set(final) == {
        "pending",
        "committed",
        "transient_fallbacks",
        "descriptor_fallbacks",
        "bounded_wait_count",
        "bounded_wait_time_ns",
    }
    batch = _s2_result(session, ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    _s1_replay_all(session.ledger)


def test_s2_host_enqueued_does_not_retire_input_or_gpu_storage(s2_native_writeback):
    session = s2_native_writeback(capacity=1)
    case = _s2_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    session.words.wait(inputs, gate.data_ptr(), 1)
    ticket = _s2_submit(case, inputs).ticket
    try:
        session.worker.wait_native(ticket, phase="host_enqueued", timeout_s=5)
        state = session.ledger.task_state(ticket)
        assert state["host_enqueued"] and not state["gpu_retired"]
        assert not state["inputs_retired"] and not state["resources_released"]
        snapshot = session.ledger.snapshot()
        assert snapshot.execution_slots == 1 and snapshot.free_scratch_slots == 0
        assert snapshot.metrics["pending"] == 2
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=0.02)
        with pytest.raises(RuntimeError, match="started|cancel"):
            session.worker.cancel_native(ticket)
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    assert session.ledger.snapshot().execution_slots == 0
    assert session.ledger.snapshot().free_scratch_slots == 0
    _s2_assert_case(case)
    batch = _s2_result(session, ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    _s1_replay_all(session.ledger)


def test_s2_batched_status_ignores_unselected_headers(s2_native_writeback):
    session = s2_native_writeback(slots=4, capacity=2, descriptor_slots=6)
    first = _s2_case(session, layer="snapshot-2")
    last = _s2_case(session, layer="snapshot-5")
    _s2_ack(session, 3, 99999, fault=7).synchronize()
    _s2_ack(session, 4, 99999, fault=9).synchronize()
    tickets = [_s2_submit(case).ticket for case in (first, last)]
    for ticket in tickets:
        session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    batches = [_s2_result(session, ticket) for ticket in tickets]
    assert [batch.descriptor_slot for batch in batches] == [2, 5]
    for batch in batches:
        _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    for ticket in tickets:
        session.worker.wait_native(ticket, phase="terminal", timeout_s=5)
        assert not session.ledger.task_state(ticket)["failed"]
    assert session.ledger.snapshot().metrics["committed"] == 4
    _s1_replay_all(session.ledger)
    assert not session.ledger.snapshot().has_inflight


def test_s2_old_foreign_unready_and_duplicate_descriptor_acks(s2_native_writeback):
    session = s2_native_writeback()
    first = _s2_case(session)
    first_ticket = _s2_submit(first).ticket
    session.worker.wait_native(first_ticket, phase="gpu_retired", timeout_s=5)
    first_batch = _s2_result(session, first_ticket)
    _s2_assert_case(first)
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    before = _s1_snapshot(session.ledger)
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    assert _s1_snapshot(session.ledger) == before
    _s1_replay_all(session.ledger)

    second = _s2_case(session)
    ticket = _s2_submit(second).ticket
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, ticket)
    assert batch.writeback_seq > first_batch.writeback_seq
    before = _s1_snapshot(session.ledger)
    # Old completion in the reused slot, and a future completion in a foreign slot.
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    _s2_ack(session, 1, batch.writeback_seq + 100).synchronize()
    with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
        session.worker.wait_native_holding_gil_for_test(
            ticket,
            phase="ack",
            timeout_s=0.02,
        )
    assert _s1_snapshot(session.ledger) == before
    assert not session.ledger.task_state(ticket)["ack"]
    _s2_ack(session, 0, batch.writeback_seq, ready=1).synchronize()
    with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
        session.worker.wait_native(ticket, phase="ack", timeout_s=0.02)
    assert _s1_snapshot(session.ledger) == before
    _s2_ack(session, 0, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    assert session.ledger.snapshot().metrics["committed"] == 4
    _s2_assert_case(second)
    _s1_replay_all(session.ledger)


@pytest.mark.parametrize("fault", ["future_sequence", "remote_fault"])
def test_s2_descriptor_fault_latches_without_releasing_current_slots(
    s2_native_writeback,
    fault,
):
    session = s2_native_writeback()
    first = _s2_case(session)
    first_ticket = _s2_submit(first).ticket
    session.worker.wait_native(first_ticket, phase="gpu_retired", timeout_s=5)
    first_batch = _s2_result(session, first_ticket)
    _s2_assert_case(first)
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    failed = _s2_case(session)
    ticket = _s2_submit(failed).ticket
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, ticket)
    before = _s1_snapshot(session.ledger)
    error = "ACK mismatch or fault"
    session.expected_close_error = error
    _s2_ack(
        session,
        batch.descriptor_slot,
        batch.writeback_seq + int(fault == "future_sequence"),
        fault=int(fault == "remote_fault"),
    ).synchronize()
    with pytest.raises(RuntimeError, match=error):
        session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    state = _s1_snapshot(session.ledger)
    assert state["failure"]
    for field in ("metrics", "descriptors", "pins", "free_scratch_slots"):
        assert state[field] == before[field]
    assert not session.ledger.task_state(ticket)["ack"]
    assert not _s2_result(session, ticket).terminal
    with pytest.raises(RuntimeError, match=error):
        _s2_submit(_s2_case(session, layer=LAYER_B))
    # A later valid ACK cannot erase the latched fault or recycle its reservation.
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    assert _s1_snapshot(session.ledger) == state
    results = session.ledger.results()
    assert results[0].ticket.sequence == first_ticket.sequence
    assert results[0].terminal and results[0].order < results[1].order
    session.ledger.confirm_result(results[0].order, 2, 2, terminal_consumed=True)
    assert _s2_result(session, ticket).request_applied == 0
    _s2_assert_case(failed)


@pytest.mark.parametrize("stage", ["before_process", "before_publish", "after_publish"])
def test_s2_local_failure_retires_inputs_and_preserves_success_prefix(
    s2_native_writeback,
    stage,
):
    session = s2_native_writeback()
    first = _s2_case(session)
    first_ticket = _s2_submit(first).ticket
    session.worker.wait_native(first_ticket, phase="gpu_retired", timeout_s=5)
    first_batch = _s2_result(session, first_ticket)
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    _s2_assert_case(first)
    _s2_assert_descriptor(session, first, first_batch, acked=True)

    failed = _s2_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    inputs_ready = torch.cuda.Event()
    session.words.wait(inputs, gate.data_ptr(), 1)
    inputs_ready.record(inputs)
    session.worker.pause_for_test(True)
    getattr(session.worker, f"fail_{stage}_for_test")(True)
    error = {
        "before_process": "injected writeback pre-execution failure",
        "before_publish": "injected writeback publication failure",
        "after_publish": "injected writeback post-publication failure",
    }[stage]
    session.expected_close_error = error
    ticket = _s2_submit(failed, inputs).ticket
    try:
        with pytest.raises(RuntimeError, match=error):
            session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
        assert not inputs_ready.query()
        state = session.ledger.task_state(ticket)
        assert state["failed"] and not state["inputs_retired"]
        assert not state["gpu_retired"] and not state["resources_released"]
        results = session.ledger.results()
        assert [result.ticket.sequence for result in results] == [
            first_ticket.sequence,
            ticket.sequence,
        ]
        assert results[0].terminal and results[1].failed
        assert results[0].order < results[1].order
        assert error in results[1].error
        assert not results[1].terminal
        session.worker.wait_native(first_ticket, phase="terminal", timeout_s=0.02)
        session.ledger.confirm_result(results[0].order, 2, 2, terminal_consumed=True)
        with pytest.raises(RuntimeError, match=error):
            _s2_submit(failed)
        assert session.worker.last_submitted == 2
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.close(timeout_s=0.02, remote_stopped=True)
        assert not inputs_ready.query()
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    # A recovery event, not an old ring event, must retire all enqueued DMA.
    with pytest.raises(RuntimeError, match=error):
        session.worker.close(timeout_s=5, remote_stopped=True)
    assert inputs_ready.query()
    assert session.ledger.task_state(ticket)["inputs_retired"]
    accepted = 0 if stage == "before_process" else 2
    assert session.ledger.snapshot().metrics["pending"] == accepted
    assert session.ledger.snapshot().free_scratch_slots == 2 - accepted
    assert not _s2_result(session, ticket).terminal
    _s2_assert_case(failed, accepted=accepted)
    if stage == "after_publish":
        _s2_assert_descriptor(session, failed, _s2_result(session, ticket))
    else:
        assert torch.equal(
            session.descriptor_storage.cpu(),
            torch.tensor(list(session.expected_descriptor), dtype=torch.uint8),
        )


def test_s2_ack_does_not_recycle_scratch_before_gpu_retirement(s2_native_writeback):
    session = s2_native_writeback()
    case = _s2_case(session)
    session.worker.pause_for_test(True)
    session.worker.pause_gpu_retirement_for_test(True)
    ticket = _s2_submit(case).ticket
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    try:
        session.worker.wait_native_holding_gil_for_test(
            ticket, phase="ack", timeout_s=5
        )
        ack.synchronize()
        state = session.ledger.task_state(ticket)
        assert state["ack"] and state["host_enqueued"]
        assert not state["gpu_retired"] and not state["resources_released"]
        snapshot = session.ledger.snapshot()
        assert snapshot.free_scratch_slots == 0 and snapshot.execution_slots == 1
        assert snapshot.metrics["pending"] == 2 and snapshot.metrics["committed"] == 0
        assert snapshot.descriptors == {(0, 1): 2}
        assert not _s2_result(session, ticket).terminal
    finally:
        session.worker.pause_gpu_retirement_for_test(False)
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    assert session.ledger.snapshot().free_scratch_slots == 2
    _s2_assert_case(case)
    _s1_replay_all(session.ledger)


def test_s2_stale_status_snapshot_cannot_ack_reused_descriptor(s2_native_writeback):
    session = s2_native_writeback()
    first = _s2_case(session)
    session.worker.pause_status_apply_for_test(True)
    first_ticket = _s2_submit(first).ticket
    session.worker.wait_native(first_ticket, phase="gpu_retired", timeout_s=5)
    session.worker.wait_status_snapshot_for_test(timeout_s=5)
    first_batch = _s2_result(session, first_ticket)
    _s2_assert_case(first)
    _s2_ack(session, 0, first_batch.writeback_seq).synchronize()
    session.worker.pause_status_apply_for_test(False)
    session.worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    # The ACK may have needed additional snapshots after the first paused copy.
    first_snapshot = session.worker.wait_status_snapshot_for_test(timeout_s=5)
    _s1_replay_all(session.ledger)

    second = _s2_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    inputs, release = torch.cuda.Stream(), torch.cuda.Stream()
    inputs.wait_stream(torch.cuda.current_stream())
    session.words.wait(inputs, gate.data_ptr(), 1)
    session.worker.pause_status_apply_for_test(True)
    ticket = _s2_submit(second, inputs).ticket
    try:
        session.worker.wait_native(ticket, phase="host_enqueued", timeout_s=5)
        # This hook confirms the D2H event, not merely that its copy was issued.
        stale_snapshot = session.worker.wait_status_snapshot_for_test(
            after=first_snapshot,
            timeout_s=5,
        )
        batch = _s2_result(session, ticket)
        assert batch.descriptor_slot == first_batch.descriptor_slot
        assert batch.writeback_seq > first_batch.writeback_seq
        assert not session.ledger.task_state(ticket)["ack"]
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
        session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
        before = _s1_snapshot(session.ledger)
        session.worker.pause_status_apply_for_test(False)
        session.worker.wait_status_snapshot_for_test(after=stale_snapshot, timeout_s=5)
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_native(ticket, phase="ack", timeout_s=0.02)
        assert _s1_snapshot(session.ledger) == before
        assert not session.ledger.task_state(ticket)["ack"]
        assert before["metrics"]["committed"] == 2
        assert before["metrics"]["pending"] == 2
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
        session.worker.pause_status_apply_for_test(False)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    _s2_assert_case(second)
    _s1_replay_all(session.ledger)
    assert not session.ledger.snapshot().has_inflight


def test_s2_bound_owner_rejects_legacy_and_manual_ledger_transitions(
    s2_native_writeback,
):
    session = s2_native_writeback()
    case = _s2_case(session)
    worker, ledger = session.worker, session.ledger
    worker.pause_for_test(True)
    ticket = _s2_submit(case).ticket
    before = _s1_snapshot(ledger)
    task_before = ledger.task_state(ticket)
    legacy_args = dict(
        source_cache=case.spec.source_cache,
        persistent_cache=case.spec.persistent_cache,
        scratch_cache=session.scratch,
        remaps=case.plans[0].remaps,
        source_slots=case.source_slots,
        scratch_slots=[0, 1],
        access_steps=[101, 101],
        row_indices=[2, 2],
        table_cpu=case.spec.table_cpu,
        table_gpu=case.table_gpu,
        row_lens=[0, 0, 4],
        entries=[
            [
                case.spec.producer_ids[0],
                7,
                r.victim_logical_page_id,
                r.logical_page_id,
                i,
            ]
            for i, r in enumerate(case.plans[0].remaps)
        ],
        descriptor_ptr=session.descriptors.data_ptr(),
        descriptor_slots=2,
        descriptor_slot=0,
        layer_index=0,
        required_fetch_seq=700,
        writeback_seq=1,
        stream=torch.cuda.current_stream().cuda_stream,
    )
    forbidden = [
        lambda: worker.submit(**legacy_args),
        lambda: worker.drain(timeout_s=0),
        lambda: worker.wait_on_stream(legacy_args["stream"], timeout_s=0),
        worker.completed,
        lambda: ledger.try_submit(case.spec),
        lambda: ledger.set_plan(ticket, case.plans),
        lambda: ledger.mark_armed(ticket),
        lambda: ledger.reserve(ticket),
        lambda: ledger.mark_started(ticket),
        lambda: ledger.mark_host_enqueued(ticket),
        lambda: ledger.mark_inputs_retired(ticket),
        lambda: ledger.mark_gpu_retired(ticket),
        lambda: ledger.observe_ack(ledger.incarnation, 0, 1, 0, 1),
        lambda: ledger.cancel(ticket),
        lambda: ledger.activate({LAYER_A: 0, LAYER_B: 1}),
        lambda: ledger.close(remote_stopped=True),
    ]
    for operation in forbidden:
        with pytest.raises(RuntimeError, match="bound writeback"):
            operation()
        assert _s1_snapshot(ledger) == before
        assert ledger.task_state(ticket) == task_before
    _s2_assert_case(case, accepted=0)
    assert worker.last_submitted == 1
    worker.cancel_native(ticket)
    worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight


def test_s2_publication_order_precedes_later_cancel_with_host_completion_paused(
    s2_native_writeback,
):
    session = s2_native_writeback(capacity=2)
    first = _s2_case(session)
    second = _s2_case(session, layer=LAYER_B)
    worker, ledger = session.worker, session.ledger
    worker.pause_for_test(True)
    worker.pause_host_completion_for_test(True)
    first_ticket = _s2_submit(first).ticket
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    try:
        worker.wait_native_holding_gil_for_test(first_ticket, phase="ack", timeout_s=5)
        ack.synchronize()
        first_batch = _s2_result(session, first_ticket)
        assert first_batch.published and not first_batch.terminal
        assert not ledger.task_state(first_ticket)["host_enqueued"]
        worker.pause_for_test(True)
        second_ticket = _s2_submit(second).ticket
        worker.cancel_native(second_ticket)
        cancelled = _s2_result(session, second_ticket)
        assert cancelled.cancelled and not cancelled.published
        results = ledger.results()
        assert [r.ticket.sequence for r in results] == [
            first_ticket.sequence,
            second_ticket.sequence,
        ]
        assert first_batch.order < cancelled.order
        with pytest.raises(RuntimeError, match="published prefix"):
            ledger.confirm_result(cancelled.order, 0, 0)
    finally:
        worker.pause_host_completion_for_test(False)
        worker.pause_for_test(False)
    worker.wait_native_holding_gil_for_test(first_ticket, timeout_s=5)
    worker.wait_native_holding_gil_for_test(second_ticket, timeout_s=5)
    _s2_assert_case(first)
    _s2_assert_case(second, accepted=0)
    assert _s2_result(session, first_ticket).order == first_batch.order
    _s1_replay_all(ledger)
    assert not ledger.snapshot().has_inflight


@pytest.mark.parametrize("ready", [False, True])
def test_s2_legacy_concurrent_closers_and_waiters_preserve_results(
    native_writeback,
    ready,
):
    import threading

    worker = native_writeback.worker
    cases = [native_writeback.make_case(), native_writeback.make_case()]
    stream = torch.cuda.Stream()
    worker.pause_for_test(True)
    tickets = [worker.submit(**case.args) for case in cases]
    if ready:
        worker.wait_host_done_holding_gil_for_test(tickets[-1], timeout_s=5)
        # Complete GPU work without another worker-side event retirement call.
        torch.accelerator.synchronize()
    barrier = threading.Barrier(5)
    errors, completed = [], []

    def run(name, operation):
        try:
            barrier.wait(timeout=5)
            operation()
            completed.append(name)
        except BaseException as error:
            errors.append((name, error))

    operations = [
        ("close-1", lambda: worker.close(timeout_s=5)),
        ("close-2", lambda: worker.close(timeout_s=5)),
        ("drain", lambda: worker.drain(tickets[-1], timeout_s=5)),
        (
            "wait",
            lambda: worker.wait_on_stream(
                stream.cuda_stream,
                tickets[-1],
                timeout_s=5,
            ),
        ),
    ]
    threads = [
        threading.Thread(target=run, args=operation, daemon=True)
        for operation in operations
    ]
    for thread in threads:
        thread.start()
    try:
        barrier.wait(timeout=5)
    finally:
        worker.pause_for_test(False)
        for thread in threads:
            thread.join(timeout=6)
    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert set(completed) == {name for name, _ in operations}
    stream.synchronize()
    assert worker.completed() == tickets
    assert worker.completed() == []
    for case in cases:
        _assert_native_writeback(case)


@pytest.fixture
def s3_native_writeback(s2_native_writeback):
    if CPP is None or not hasattr(CPP, "WritebackPlanSpec"):
        pytest.skip("private S3 writeback planning extension not built")
    sessions = []

    def create(device_grouping=False, **kwargs):
        group_addr = 0
        if device_grouping:
            ext = _peer_fetch_ext()
            if ext is None or not hasattr(ext, "group_pages_waiter_address"):
                pytest.skip("device grouping extension unavailable")
            group_addr = ext.group_pages_waiter_address()
            assert group_addr
        session = s2_native_writeback(**kwargs)
        session.planner = CPP.AdmissionWorker(session.lru, 0, group_addr)
        session.s3_jobs = {}
        sessions.append(session)
        return session

    try:
        yield create
    finally:
        # Retire S3 owners before the underlying S2 fixture closes the ledger.
        for session in reversed(sessions):
            release = torch.cuda.Stream()
            for gate in session.gates:
                session.words.write(release, gate.data_ptr(), 1)
            release.synchronize()
            session.worker.pause_for_test(True)
            session.worker.pause_host_completion_for_test(False)
            session.worker.pause_gpu_retirement_for_test(False)
            session.worker.pause_status_apply_for_test(False)
            try:
                if session.expected_close_error is None:
                    for ticket, stream in session.s3_jobs.values():
                        state = session.ledger.task_state(ticket)
                        if not (state["started"] or state["cancelled"]):
                            try:
                                if state["armed"]:
                                    session.worker.cancel_native(ticket)
                                else:
                                    session.worker.cancel_native(
                                        ticket, stream.cuda_stream
                                    )
                            except RuntimeError as error:
                                if "cannot cancel started" not in str(error):
                                    raise
                session.planner.pause_plans_for_test(False)
                session.worker.pause_for_test(False)
                if session.expected_close_error is None:
                    for ticket, _ in session.s3_jobs.values():
                        session.worker.wait_native(
                            ticket, phase="plan_delivered", timeout_s=5
                        )
                        state = session.ledger.task_state(ticket)
                        if not state["cancelled"]:
                            session.worker.wait_native(
                                ticket, phase="gpu_retired", timeout_s=5
                            )
                            result = _s2_result(session, ticket)
                            if result.remaps and not state["ack"]:
                                _s2_ack(
                                    session,
                                    result.descriptor_slot,
                                    result.writeback_seq,
                                ).synchronize()
                        session.worker.wait_native(
                            ticket, phase="terminal", timeout_s=5
                        )
                    _s3_replay(session)
            finally:
                session.planner.shutdown()


def _s3_case(session, layer=LAYER_A, padding=False, warm_pins=None, empty=False):
    from types import SimpleNamespace

    seed = 4 * len(session.cases)
    source_storage, source, source_before = _s2_cache(12, session.byte_stride, seed + 1)
    persistent_storage, persistent, persistent_before = _s2_cache(
        8, session.byte_stride, seed + 2
    )
    cpu_storage = torch.full((6, 16), -901, dtype=torch.int32, pin_memory=True)
    table_cpu = cpu_storage[::2, ::2]
    ordinals = [0, 2] if padding else [0]
    row_indices = [2, 0] if padding else [2]
    for index, row in enumerate(row_indices):
        table_cpu[row, :6] = torch.tensor(
            [3 * index, 3 * index + 1, 3 * index + 2, -1, -1, -1],
            dtype=torch.int32,
        )
    gpu_storage = cpu_storage.cuda()
    spec = CPP.WritebackTaskSpec()
    spec.layer_name = layer
    spec.request_ids = [f"s3-{len(session.cases)}-{i}" for i in range(len(ordinals))]
    spec.request_generations = [7 + i for i in range(len(ordinals))]
    spec.producer_ids = [(1 << 40) + seed + i + 1 for i in range(len(ordinals))]
    spec.row_indices = row_indices
    spec.row_lens = [6] * len(ordinals)
    spec.table_cpu = table_cpu
    spec.source_cache = source
    spec.persistent_cache = persistent
    spec.staging_slot_base = 2
    spec.staging_slot_count = 6 if padding else 2
    spec.required_fetch_seq = 700 + seed
    spec.compact_slots = True
    spec.warm_pins = warm_pins if warm_pins is not None else [[] for _ in ordinals]
    plan = CPP.WritebackPlanSpec()
    plan.num_requests = 3 if padding else 1
    plan.request_ordinals = ordinals
    plan.prompt_lens = [96] * len(ordinals)
    plan.access_steps = [101 + 106 * i for i in range(len(ordinals))]
    plan.tokens_per_page = 16
    plan.staging_partition = 1
    selected = [[2, -1] for _ in range(plan.num_requests)]
    missed = [[3, 4] for _ in range(plan.num_requests)]
    if padding:
        missed[1] = [0, 1]
    if empty:
        missed = [[-1, -1] for _ in range(plan.num_requests)]
    # Invalid tokens would otherwise select both candidate victims.
    plan.page_ids = torch.tensor(
        selected + [[0, 1]] * 3, dtype=torch.int32, device="cuda"
    )
    plan.remote_pages = torch.tensor(
        missed + [[0, 1]] * 3, dtype=torch.int32, device="cuda"
    )
    plan.token_to_req = torch.tensor(
        list(range(plan.num_requests)) + [0, -1, plan.num_requests],
        dtype=torch.int32,
        device="cuda",
    )
    plan.is_valid = torch.tensor(
        [True] * plan.num_requests + [False, True, True], device="cuda"
    )
    case = SimpleNamespace(
        session=session,
        spec=spec,
        plan_spec=plan,
        source_storage=source_storage,
        source_before=source_before,
        persistent_storage=persistent_storage,
        persistent_before=persistent_before,
        cpu_storage=cpu_storage,
        cpu_before=cpu_storage.clone(),
        gpu_storage=gpu_storage,
        table_gpu=gpu_storage[::2, ::2],
    )
    session.cases.append(case)
    _s3_oracle(case)
    return case


def _s3_oracle(case):
    from types import SimpleNamespace

    spec, plan = case.spec, case.plan_spec
    case.original = SimpleNamespace(
        layer_name=spec.layer_name,
        group_idx=spec.group_idx,
        request_ids=list(spec.request_ids),
        request_generations=list(spec.request_generations),
        producer_ids=list(spec.producer_ids),
        row_indices=list(spec.row_indices),
        row_lens=list(spec.row_lens),
        required_fetch_seq=spec.required_fetch_seq,
        staging_slot_base=spec.staging_slot_base,
    )
    case.input_names = ("page_ids", "remote_pages", "token_to_req", "is_valid")
    case.inputs = [getattr(plan, name) for name in case.input_names]
    case.input_values = [value.cpu().clone() for value in case.inputs]
    selected, missed = _torch_reference_group(*case.input_values, plan.num_requests)
    case.oracle = WorkerKVLRU(protected_sink_pages=0)
    case.expected_plans, case.expected_remaps = [], []
    case.source_slots, case.remap_steps, case.entries = [], [], []
    case.planned_states = {}
    case.rows = []
    for index, ordinal in enumerate(plan.request_ordinals):
        row = spec.table_cpu[spec.row_indices[index], : spec.row_lens[index]].tolist()
        case.rows.append(row)
        identity = dict(
            request_id=spec.request_ids[index],
            request_generation=spec.request_generations[index],
            layer_name=spec.layer_name,
            group_idx=spec.group_idx,
        )
        step = plan.access_steps[index]
        case.oracle.sync_row(
            **identity,
            block_row=row,
            prompt_len=plan.prompt_lens[index],
            tokens_per_page=plan.tokens_per_page,
            access_step=step,
        )
        case.oracle.touch(
            **identity, logical_page_ids=selected[ordinal], access_step=step
        )
        remaps, fallback = case.oracle.plan(
            **identity,
            miss_page_ids=missed[ordinal],
            selected_page_ids=selected[ordinal],
            access_step=step,
            pinned_page_ids=spec.warm_pins[index],
        )
        base = sum(len(pages) for pages in missed[:ordinal])
        slots = [base + missed[ordinal].index(r.logical_page_id) for r in remaps]
        case.expected_plans.append(
            (
                spec.request_ids[index],
                spec.request_generations[index],
                step,
                [(_remap_tuple(r), slot) for r, slot in zip(remaps, slots)],
                fallback,
            )
        )
        for remap, slot in zip(remaps, slots):
            case.source_slots.append(spec.staging_slot_base + slot)
            case.remap_steps.append(step)
            case.entries.append(
                [
                    spec.producer_ids[index],
                    spec.request_generations[index],
                    remap.victim_logical_page_id,
                    remap.logical_page_id,
                    len(case.expected_remaps),
                ]
            )
            case.expected_remaps.append(remap)
        key = (spec.request_ids[index], spec.request_generations[index])
        case.planned_states[key] = _py_state_dump(case.oracle, *key, spec.layer_name)


def _s3_submit(case, stream=None, timeout_s=30.0):
    if stream is None:
        stream = torch.cuda.current_stream()
    submission = case.session.planner.submit_writeback(
        case.session.worker,
        case.spec,
        case.table_gpu,
        case.plan_spec,
        stream.cuda_stream,
        timeout_s=timeout_s,
    )
    if submission.status == "accepted":
        case.session.s3_jobs[submission.ticket.sequence] = (submission.ticket, stream)
    return submission


def _s3_arm(session, ticket, stream=None):
    if stream is None:
        stream = torch.cuda.current_stream()
    session.worker.arm_native(ticket, stream.cuda_stream)


def _s3_replay(session):
    for result in session.ledger.results():
        count = 0 if result.cancelled else len(result.remaps)
        session.ledger.confirm_result(
            result.order, count, count, terminal_consumed=result.terminal
        )
        if result.terminal:
            session.s3_jobs.pop(result.ticket.sequence, None)


def _s3_finish(case, ticket):
    session = case.session
    session.worker.wait_native(ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, ticket)
    if batch.remaps:
        _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    return _s2_result(session, ticket)


def test_s3_hot_selected_victim_install_waits_for_attention(s3_native_writeback):
    """A victim the step reads is overwritten only after the layer's attention.

    The fetch has already landed, so the fetch-landed spin alone would let the
    install run immediately. The model stream instead sleeps, then rewrites
    the victim block (standing in for attention still using it), then arms:
    the install must land after that write.
    """
    ext = _peer_fetch_ext()
    if ext is None or not hasattr(ext, "completion_waiter_address"):
        pytest.skip("peer-fetch extension without the completion waiter")
    session = s3_native_writeback(
        fetch_landed_addr=ext.completion_waiter_address(),
        lru_kwargs=_hot_policy_kwargs((1, "none", 1.5, True)),
    )
    case = _s3_case(session)
    spec, plan = case.spec, case.plan_spec
    # Page 3 carries three top-k slots and resident pages 0-2 one each, so the
    # single swap evicts page 0 (block 0), which this step reads.
    plan.page_ids = torch.tensor(
        [[0, 1, 2, 3, 3, 3, 4, -1]], dtype=torch.int32, device="cuda"
    )
    plan.remote_pages = torch.tensor(
        [[-1, -1, -1, 3, 3, 3, 4, -1]], dtype=torch.int32, device="cuda"
    )
    plan.token_to_req = torch.tensor([0], dtype=torch.int32, device="cuda")
    plan.is_valid = torch.tensor([True], device="cuda")
    control = _FakeControlBlock(torch.device("cuda", 0))
    control.warm_cross_stream_scheduling(ext)
    spec.control_ptr, spec.fetch_seq = control.control_ptr, 9
    control.release(9)
    torch.accelerator.synchronize()

    submission = _s3_submit(case)
    assert submission.status == "accepted"
    staged = spec.source_cache[spec.staging_slot_base].clone()
    torch.cuda._sleep(600_000_000)
    spec.persistent_cache[0].fill_(7)
    _s3_arm(session, submission.ticket)
    session.worker.wait_native(submission.ticket, phase="gpu_retired", timeout_s=10)
    torch.accelerator.synchronize()
    batch = _s2_result(session, submission.ticket)
    assert [
        (r.victim_logical_page_id, r.logical_page_id, r.victim_selected)
        for r in batch.remaps
    ] == [(0, 3, True)]
    assert torch.equal(spec.persistent_cache[0], staged)
    assert control.fault_code() == 0


def _s3_assert_planned_state(case, allow_unplanned=False):
    for key, expected in case.planned_states.items():
        actual = _cpp_state_dump(case.session.lru, *key, case.original.layer_name)
        if allow_unplanned and actual is None:
            continue
        assert actual == expected


def _s3_assert_unwritten(case):
    assert torch.equal(case.source_storage.cpu(), case.source_before)
    assert torch.equal(case.persistent_storage.cpu(), case.persistent_before)
    assert torch.equal(case.cpu_storage, case.cpu_before)
    assert torch.equal(case.gpu_storage.cpu(), case.cpu_before)
    assert torch.equal(
        case.session.scratch_storage.cpu(), case.session.expected_scratch
    )
    assert torch.equal(
        case.session.descriptor_storage.cpu(),
        torch.tensor(list(case.session.expected_descriptor), dtype=torch.uint8),
    )


def _s3_assert_case(case, batch):
    from types import SimpleNamespace

    session, original = case.session, case.original
    assert _native_plan_dump(batch.results) == case.expected_plans
    assert [(p.row_index, p.row_length) for p in batch.results] == list(
        zip(original.row_indices, original.row_lens)
    )
    assert [_remap_tuple(r) for r in batch.remaps] == [
        _remap_tuple(r) for r in case.expected_remaps
    ]
    assert batch.source_slots == case.source_slots
    assert batch.scratch_slots == list(range(len(case.expected_remaps)))
    assert [list(entry) for entry in batch.entries] == case.entries
    expected_persistent = case.persistent_before.clone()
    expected_cpu = case.cpu_before.clone()
    stride = session.byte_stride
    source = case.source_before[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    persistent = expected_persistent[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    scratch = session.expected_scratch[1:-1:2, :2, 11 : 11 + 584 * stride : stride]
    for index, remap in enumerate(case.expected_remaps):
        scratch[index].copy_(persistent[remap.target_block_id])
        persistent[remap.target_block_id].copy_(source[case.source_slots[index]])
        request = original.request_ids.index(remap.request_id)
        row = expected_cpu[::2, ::2][original.row_indices[request]]
        row[remap.victim_logical_page_id] = -1
        row[remap.logical_page_id] = remap.target_block_id
        case.oracle.commit([remap], access_step=case.remap_steps[index])
    assert torch.equal(case.source_storage.cpu(), case.source_before)
    assert torch.equal(case.persistent_storage.cpu(), expected_persistent)
    assert torch.equal(session.scratch_storage.cpu(), session.expected_scratch)
    assert torch.equal(case.cpu_storage, expected_cpu)
    assert torch.equal(case.gpu_storage.cpu(), expected_cpu)
    for key in case.planned_states:
        assert _cpp_state_dump(session.lru, *key, original.layer_name) == (
            _py_state_dump(case.oracle, *key, original.layer_name)
        )
    _s2_assert_descriptor(
        session, SimpleNamespace(spec=original), batch, acked=batch.terminal
    )


@pytest.mark.parametrize("first_action", ["plan", "arm"])
@pytest.mark.parametrize("byte_stride", [1, 2])
@pytest.mark.parametrize("device_grouping", [False, True])
def test_s3_plan_and_arm_are_independent_native_tail(
    s3_native_writeback, first_action, byte_stride, device_grouping
):
    session = s3_native_writeback(
        byte_stride=byte_stride, device_grouping=device_grouping
    )
    case = _s3_case(session)
    following = _s3_case(session, layer=LAYER_B)
    session.planner.pause_plans_for_test(True)
    session.worker.pause_for_test(True)
    submission = _s3_submit(case)
    assert submission.status == "accepted"
    ticket = submission.ticket
    assert session.ledger.block_rows(ticket) == case.rows
    state = session.ledger.task_state(ticket)
    assert not state["armed"] and not state["plan_ready"]
    assert session.lru.num_states() == 0
    assert session.ledger.snapshot().pending_request_ids == set(
        case.original.request_ids
    )
    before = _s1_snapshot(session.ledger)
    # The caller still owes this arm; a full queue must not wait for it.
    assert _s3_submit(following).status == "task_capacity"
    assert _s1_snapshot(session.ledger) == before
    if first_action == "plan":
        session.planner.pause_plans_for_test(False)
        session.worker.wait_native(ticket, phase="plan_ready", timeout_s=5)
        state = session.ledger.task_state(ticket)
        assert state["plan_ready"] and not state["armed"]
        assert not state["reserved"]
        _s3_assert_planned_state(case)
        _s3_arm(session, ticket)
    else:
        _s3_arm(session, ticket)
        session.worker.wait_native(ticket, phase="armed", timeout_s=5)
        state = session.ledger.task_state(ticket)
        assert state["armed"] and not state["plan_ready"]
        assert not state["reserved"]
        session.planner.pause_plans_for_test(False)
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    # No plan delivery, reap, or Python callback can acquire the GIL here.
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    ack.synchronize()
    state = session.ledger.task_state(ticket)
    for phase in (
        "plan_ready",
        "grouping_retired",
        "plan_delivered",
        "armed",
        "inputs_retired",
        "gpu_retired",
        "resources_released",
        "terminal",
    ):
        assert state[phase]
    batch = _s2_result(session, ticket)
    _s3_assert_case(case, batch)
    snapshot = session.ledger.snapshot()
    assert snapshot.execution_slots == 0 and snapshot.unreplayed_records == 1
    assert snapshot.free_scratch_slots == 2 and not snapshot.pins
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_unarmed_task_does_not_block_independent_task_or_old_ack(
    s3_native_writeback,
):
    session = s3_native_writeback(capacity=2)
    old = _s3_case(session, layer=LAYER_B)
    old_ticket = _s3_submit(old).ticket
    _s3_arm(session, old_ticket)
    session.worker.wait_native(old_ticket, phase="gpu_retired", timeout_s=5)
    old_batch = _s2_result(session, old_ticket)
    parked = _s3_case(session)
    parked_ticket = _s3_submit(parked).ticket
    session.worker.wait_native(parked_ticket, phase="plan_ready", timeout_s=5)
    assert not session.ledger.task_state(parked_ticket)["armed"]
    _s2_ack(session, old_batch.descriptor_slot, old_batch.writeback_seq).synchronize()
    session.worker.wait_native_holding_gil_for_test(old_ticket, timeout_s=5)
    _s3_assert_case(old, _s2_result(session, old_ticket))
    _s3_replay(session)
    following = _s3_case(session, layer=LAYER_B)
    submission = _s3_submit(following)
    assert submission.status == "accepted"
    _s3_arm(session, submission.ticket)
    _s3_assert_case(following, _s3_finish(following, submission.ticket))
    assert not session.ledger.task_state(parked_ticket)["reserved"]
    session.worker.cancel_native(parked_ticket, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native_holding_gil_for_test(parked_ticket, timeout_s=5)
    _s3_assert_unwritten(parked)
    _s3_assert_planned_state(parked)
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


@pytest.mark.parametrize("device_grouping", [False, True])
def test_s3_capacity_one_reuses_inputs_beyond_legacy_event_ring(
    s3_native_writeback, device_grouping
):
    session = s3_native_writeback(
        capacity=1, completions=1, device_grouping=device_grouping
    )
    reusable = None
    for sequence in range(1, 21):
        case = _s3_case(session)
        if reusable is None:
            reusable = case.inputs
        else:
            for name, tensor, value in zip(
                case.input_names, reusable, case.input_values
            ):
                tensor.copy_(value)
                setattr(case.plan_spec, name, tensor)
            case.inputs = reusable
        session.worker.pause_for_test(True)
        submission = _s3_submit(case)
        assert submission.status == "accepted"
        ticket = submission.ticket
        assert ticket.sequence == sequence
        _s3_arm(session, ticket)
        ack = _s2_ack(session, 0, sequence, wait_ready=True)
        session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
        ack.synchronize()
        _s3_assert_case(case, _s2_result(session, ticket))
        session.worker.wait_native(ticket, phase="inputs_retired", timeout_s=5)
        for tensor in reusable:
            tensor.fill_(0 if tensor.dtype == torch.bool else -37)
        torch.cuda.current_stream().synchronize()
        following = _s3_case(session, layer=LAYER_B)
        before = _s1_snapshot(session.ledger)
        assert _s3_submit(following).status == "replay_required"
        assert _s1_snapshot(session.ledger) == before
        assert before["execution_slots"] == 0 and before["free_scratch_slots"] == 2
        _s3_replay(session)
        assert not session.ledger.snapshot().has_inflight


@pytest.mark.parametrize("first_action", ["cancel", "plan"])
@pytest.mark.parametrize("armed", [False, True])
def test_s3_cancel_waits_for_grouping_and_attention_without_revival(
    s3_native_writeback, first_action, armed
):
    session = s3_native_writeback(capacity=1)
    case = _s3_case(session)
    following = _s3_case(session, layer=LAYER_B)
    grouping_gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    attention_gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.extend([grouping_gate, attention_gate])
    inputs, attention, release = (torch.cuda.Stream() for _ in range(3))
    inputs.wait_stream(torch.cuda.current_stream())
    attention.wait_stream(torch.cuda.current_stream())
    grouping_done, attention_done = torch.cuda.Event(), torch.cuda.Event()
    if first_action == "cancel":
        session.planner.pause_plans_for_test(True)
        session.words.wait(inputs, grouping_gate.data_ptr(), 1)
    grouping_done.record(inputs)
    session.words.wait(attention, attention_gate.data_ptr(), 1)
    attention_done.record(attention)
    session.worker.pause_for_test(True)
    ticket = _s3_submit(case, inputs).ticket
    try:
        if first_action == "plan":
            session.worker.wait_native(ticket, phase="plan_ready", timeout_s=5)
        if armed:
            _s3_arm(session, ticket, attention)
            session.worker.cancel_native(ticket)
        else:
            session.worker.cancel_native(ticket, attention.cuda_stream)
        state = session.ledger.task_state(ticket)
        assert state["cancelled"] and not state["reserved"]
        assert not state["inputs_retired"] and not state["resources_released"]
        assert not attention_done.query()
        assert _s3_submit(following, timeout_s=0).status == "task_capacity"
        if first_action == "cancel":
            assert not grouping_done.query() and not state["plan_ready"]
            session.planner.pause_plans_for_test(False)
            with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
                session.worker.wait_native(ticket, phase="terminal", timeout_s=0.02)
            session.words.write(release, grouping_gate.data_ptr(), 1)
            release.synchronize()
        session.worker.wait_native(ticket, phase="grouping_retired", timeout_s=5)
        session.worker.wait_native(ticket, phase="plan_delivered", timeout_s=5)
        assert grouping_done.query() and not attention_done.query()
        state = session.ledger.task_state(ticket)
        assert not state["inputs_retired"] and not state["resources_released"]
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|timeout"):
            session.worker.wait_native(ticket, phase="terminal", timeout_s=0.02)
        assert session.ledger.snapshot().execution_slots == 1
        assert not _s2_result(session, ticket).published
    finally:
        session.planner.pause_plans_for_test(False)
        session.words.write(release, grouping_gate.data_ptr(), 1)
        session.words.write(release, attention_gate.data_ptr(), 1)
        release.synchronize()
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    state = session.ledger.task_state(ticket)
    assert state["cancelled"] and state["terminal"] and state["inputs_retired"]
    assert not state["reserved"] and not state["started"]
    assert attention_done.query()
    _s3_assert_unwritten(case)
    _s3_assert_planned_state(case, allow_unplanned=first_action == "cancel")
    assert session.ledger.snapshot().metrics["committed"] == 0
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


@pytest.mark.parametrize("alias", ["layer", "cpu", "gpu", "persistent", "staging"])
def test_s3_predecessor_gate_precedes_registration_and_snapshot(
    s3_native_writeback, alias
):
    session = s3_native_writeback(capacity=2)
    first = _s3_case(session)
    following = _s3_case(session, layer=LAYER_A if alias == "layer" else LAYER_B)
    if alias == "cpu":
        following.spec.table_cpu = first.spec.table_cpu.view_as(first.spec.table_cpu)
    elif alias == "gpu":
        following.table_gpu = first.table_gpu.view_as(first.table_gpu)
    elif alias == "persistent":
        following.spec.persistent_cache = first.spec.persistent_cache.view_as(
            first.spec.persistent_cache
        )
    elif alias == "staging":
        following.spec.source_cache = first.spec.source_cache.view_as(
            first.spec.source_cache
        )
        following.spec.staging_slot_base = first.spec.staging_slot_base + 1
    session.planner.pause_plans_for_test(True)
    first_ticket = _s3_submit(first).ticket
    before = _s1_snapshot(session.ledger)
    rejected = _s3_submit(following)
    assert rejected.status == "predecessor_pending"
    assert rejected.predecessor.sequence == first_ticket.sequence
    assert rejected.predecessor.incarnation == first_ticket.incarnation
    assert rejected.wait_phase == (
        "inputs_retired" if alias == "staging" else "host_enqueued"
    )
    assert _s1_snapshot(session.ledger) == before
    assert session.lru.num_states() == 0
    assert session.worker.last_submitted == first_ticket.sequence
    session.planner.pause_plans_for_test(False)
    _s3_arm(session, first_ticket)
    _s3_assert_case(first, _s3_finish(first, first_ticket))
    _s3_replay(session)
    # A rejected submission must not retain the pre-commit row snapshot.
    committed = first.spec.table_cpu[2, :6].clone()
    assert committed.tolist() != first.rows[0]
    following.spec.table_cpu[2, :6].copy_(committed)
    session.planner.pause_plans_for_test(True)
    submission = _s3_submit(following)
    assert submission.status == "accepted"
    assert submission.ticket.sequence == first_ticket.sequence + 1
    assert session.ledger.block_rows(submission.ticket) == [committed.tolist()]
    session.worker.cancel_native(
        submission.ticket, torch.cuda.current_stream().cuda_stream
    )
    session.planner.pause_plans_for_test(False)
    session.worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
    assert _s2_result(session, submission.ticket).cancelled
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_disjoint_stacked_tables_and_packed_pages_submit_before_host_done(
    s3_native_writeback,
):
    session = s3_native_writeback(capacity=2, slots=4)
    cases = [_s3_case(session, layer=layer) for layer in (LAYER_A, LAYER_B)]
    tables = torch.stack([case.spec.table_cpu for case in cases]).pin_memory()
    gpu_tables = tables.cuda()
    page_width = 2 * 584
    cache = torch.zeros((8, 2 * page_width), dtype=torch.uint8, device="cuda")
    expected = cache.clone()
    for index, case in enumerate(cases):
        view = cache[:, index * page_width : (index + 1) * page_width].view(8, 2, 584)
        view.copy_(case.spec.persistent_cache)
        case.spec.persistent_cache = view
        case.spec.table_cpu, case.table_gpu = tables[index], gpu_tables[index]
    expected.copy_(cache)
    torch.accelerator.synchronize()
    session.planner.pause_plans_for_test(True)
    tickets = []
    try:
        for case in cases:
            submission = _s3_submit(case)
            assert submission.status == "accepted"
            tickets.append(submission.ticket)
        assert all(
            not session.ledger.task_state(ticket)["host_enqueued"] for ticket in tickets
        )
        assert session.lru.num_states() == 0
        assert [session.ledger.block_rows(ticket) for ticket in tickets] == [
            case.rows for case in cases
        ]
        for ticket in tickets:
            _s3_arm(session, ticket)
    finally:
        session.planner.pause_plans_for_test(False)
    for index, (case, ticket) in enumerate(zip(cases, tickets, strict=True)):
        batch = _s3_finish(case, ticket)
        assert len(batch.remaps) == 2
        expected_view = expected[:, index * page_width : (index + 1) * page_width].view(
            8, 2, 584
        )
        for remap, slot in zip(batch.remaps, batch.source_slots, strict=True):
            expected_view[remap.target_block_id].copy_(case.spec.source_cache[slot])
            assert case.spec.table_cpu[2, remap.victim_logical_page_id] == -1
            assert (
                case.spec.table_cpu[2, remap.logical_page_id] == remap.target_block_id
            )
    assert torch.equal(cache, expected)
    assert torch.equal(gpu_tables.cpu(), tables)
    _s3_replay(session)


@pytest.mark.parametrize("device_grouping", [False, True])
def test_s3_padding_ordinals_preserve_compact_source_offsets(
    s3_native_writeback, device_grouping
):
    session = s3_native_writeback(slots=4, device_grouping=device_grouping)
    case = _s3_case(session, padding=True)
    assert case.plan_spec.request_ordinals == [0, 2]
    assert case.source_slots == [2, 3, 6, 7]
    ticket = _s3_submit(case).ticket
    _s3_arm(session, ticket)
    _s3_assert_case(case, _s3_finish(case, ticket))
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


@pytest.mark.parametrize("kind", ["all_transient", "empty_remaps"])
def test_s3_empty_plans_are_processed_once_without_lru_retouch(
    s3_native_writeback, kind
):
    session = s3_native_writeback()
    case = _s3_case(
        session,
        warm_pins=[[0, 1]] if kind == "all_transient" else None,
        empty=kind == "empty_remaps",
    )
    assert not case.expected_remaps
    assert case.expected_plans[0][-1] == ([3, 4] if kind == "all_transient" else [])
    ticket = _s3_submit(case).ticket
    _s3_arm(session, ticket)
    batch = _s3_finish(case, ticket)
    assert batch.terminal and not batch.remaps
    state = session.ledger.task_state(ticket)
    assert state["plan_ready"] and state["plan_delivered"]
    assert state["inputs_retired"] and state["resources_released"]
    _s3_assert_case(case, batch)
    snapshot = session.ledger.snapshot()
    assert snapshot.free_scratch_slots == 2 and not snapshot.descriptors
    assert snapshot.execution_slots == 0 and snapshot.metrics["committed"] == 0
    key = (case.original.request_ids[0], case.original.request_generations[0])
    assert _cpp_state_dump(session.lru, *key, LAYER_A)["frequency"][2] == 1
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_submission_snapshots_mutable_specs_metadata_and_warm_pins(
    s3_native_writeback,
):
    session = s3_native_writeback(slots=4)
    case = _s3_case(session, padding=True, warm_pins=[[0], [0]])
    replacement = _s3_case(session, layer=LAYER_B)
    session.planner.pause_plans_for_test(True)
    ticket = _s3_submit(case).ticket
    assert session.ledger.planning_pins(ticket) == [[0], [0]]
    spec, plan = case.spec, case.plan_spec
    spec.layer_name = LAYER_B
    spec.request_ids = ["mutated"]
    spec.request_generations = [999]
    spec.producer_ids = [9]
    spec.row_indices = [0]
    spec.row_lens = [0]
    spec.warm_pins = [[0, 1, 2, 3, 4, 5]]
    spec.table_cpu = replacement.spec.table_cpu
    spec.source_cache = replacement.spec.source_cache
    spec.persistent_cache = replacement.spec.persistent_cache
    spec.staging_slot_base = 0
    spec.staging_slot_count = 0
    spec.required_fetch_seq = 999
    plan.num_requests = 1
    plan.request_ordinals = [2, 0]
    plan.prompt_lens = [0, 0]
    plan.access_steps = [999, 999]
    plan.tokens_per_page = 1
    plan.staging_partition = 0
    for name in case.input_names:
        setattr(plan, name, getattr(replacement.plan_spec, name))
    assert session.ledger.block_rows(ticket) == case.rows
    assert session.ledger.planning_pins(ticket) == [[0], [0]]
    assert session.lru.num_states() == 0
    session.planner.pause_plans_for_test(False)
    session.worker.wait_native(ticket, phase="plan_ready", timeout_s=5)
    _s3_assert_planned_state(case)
    _s3_arm(session, ticket)
    _s3_assert_case(case, _s3_finish(case, ticket))
    _s3_assert_unwritten(replacement)
    assert session.lru.debug_state("mutated", 999, LAYER_B, 0) is None
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_mutated_live_row_fails_reservation_not_snapshot_planning(
    s3_native_writeback,
):
    session = s3_native_writeback()
    case = _s3_case(session)
    session.planner.pause_plans_for_test(True)
    session.worker.pause_for_test(True)
    ticket = _s3_submit(case).ticket
    case.spec.table_cpu[2, 0] = 7
    assert session.ledger.block_rows(ticket) == case.rows
    session.planner.pause_plans_for_test(False)
    session.worker.wait_native(ticket, phase="plan_ready", timeout_s=5)
    _s3_assert_planned_state(case)
    _s3_arm(session, ticket)
    error = "live expected-old mapping mismatch"
    session.expected_close_error = error
    with pytest.raises(RuntimeError, match=error):
        session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    state = session.ledger.task_state(ticket)
    assert state["failed"] and not state["reserved"]
    assert not _s2_result(session, ticket).published
    assert session.ledger.snapshot().metrics["pending"] == 0
    assert session.ledger.snapshot().free_scratch_slots == 2
    _s3_assert_planned_state(case)
    assert torch.equal(case.persistent_storage.cpu(), case.persistent_before)
    assert torch.equal(case.gpu_storage.cpu(), case.cpu_before)
    assert case.spec.table_cpu[2, 0].item() == 7


@pytest.mark.parametrize("ordinals", [[], [0, 0], [-1, 2], [0, 3]])
def test_s3_invalid_ordinals_do_not_register_a_task(s3_native_writeback, ordinals):
    session = s3_native_writeback(slots=4)
    case = _s3_case(session, padding=True)
    case.plan_spec.request_ordinals = ordinals
    before = _s1_snapshot(session.ledger)
    with pytest.raises((RuntimeError, ValueError), match="ordinal|metadata"):
        _s3_submit(case)
    assert _s1_snapshot(session.ledger) == before
    assert session.lru.num_states() == 0 and session.worker.last_submitted == 0
    case.plan_spec.request_ordinals = [0, 2]
    ticket = _s3_submit(case).ticket
    assert ticket.sequence == 1
    _s3_arm(session, ticket)
    _s3_assert_case(case, _s3_finish(case, ticket))
    _s3_replay(session)


def test_s3_native_submission_never_calls_legacy_python_handlers(
    s3_native_writeback, monkeypatch
):
    from vllm.v1.unified_kv import worker_placement
    from vllm.v1.unified_kv.writeback_worker import BgCopyWorker, NativeCopyWorker

    session = s3_native_writeback()
    case = _s3_case(session)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("S3 must not enter the legacy Python admission path")

    monkeypatch.setattr(worker_placement, "admit_worker_pages", forbidden)
    for name in ("submit", "submit_plan", "signal_consumed", "drain"):
        monkeypatch.setattr(worker_placement.AdmissionPipeline, name, forbidden)
    monkeypatch.setattr(NativeCopyWorker, "submit_batch", forbidden)
    monkeypatch.setattr(BgCopyWorker, "submit", forbidden)
    session.worker.pause_for_test(True)
    submission = _s3_submit(case)
    assert submission.status == "accepted"
    _s3_arm(session, submission.ticket)
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    session.worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
    ack.synchronize()
    assert calls == []
    _s3_assert_case(case, _s2_result(session, submission.ticket))
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_armed_capacity_wait_releases_gil_and_advances_native_work(
    s3_native_writeback,
):
    import threading

    session = s3_native_writeback(capacity=1)
    first = _s3_case(session)
    following = _s3_case(session, layer=LAYER_B, empty=True)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    attention, release = torch.cuda.Stream(), torch.cuda.Stream()
    attention.wait_stream(torch.cuda.current_stream())
    session.words.wait(attention, gate.data_ptr(), 1)
    ticket = _s3_submit(first).ticket
    _s3_arm(session, ticket, attention)
    session.worker.wait_native(ticket, phase="host_enqueued", timeout_s=5)
    assert not session.ledger.task_state(ticket)["inputs_retired"]
    ack = _s2_ack(session, 0, 1, wait_ready=True)
    errors, observed = [], []

    def release_when_waiting():
        try:
            session.worker.wait_capacity_waiter_for_test(timeout_s=5)
            observed.append(session.ledger.snapshot().execution_slots)
            session.words.write(release, gate.data_ptr(), 1)
            release.synchronize()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=release_when_waiting, daemon=True)
    thread.start()
    try:
        # Only this thread holds the GIL on entry; the waiter must release it.
        submission = _s3_submit(following, timeout_s=5)
        assert submission.status == "accepted"
    finally:
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors and observed == [1]
    assert submission.ticket.sequence == ticket.sequence + 1
    session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
    ack.synchronize()
    _s3_assert_case(first, _s2_result(session, ticket))
    _s3_arm(session, submission.ticket)
    _s3_assert_case(following, _s3_finish(following, submission.ticket))
    _s3_replay(session)
    assert not session.ledger.snapshot().has_inflight


def test_s3_sibling_failure_allows_retirement_of_auto_cancelled_unarmed_task(
    s3_native_writeback,
):
    session = s3_native_writeback(capacity=2)
    failed = _s3_case(session)
    parked = _s3_case(session, layer=LAYER_B)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    attention, release = torch.cuda.Stream(), torch.cuda.Stream()
    attention.wait_stream(torch.cuda.current_stream())
    session.words.wait(attention, gate.data_ptr(), 1)
    consumed = torch.cuda.Event()
    consumed.record(attention)
    session.planner.pause_plans_for_test(True)
    session.worker.pause_for_test(True)
    failed_ticket = _s3_submit(failed).ticket
    parked_ticket = _s3_submit(parked).ticket
    _s3_arm(session, failed_ticket)
    session.planner.pause_plans_for_test(False)
    session.worker.wait_native(parked_ticket, phase="plan_ready", timeout_s=5)
    session.worker.fail_before_process_for_test(True)
    error = "injected writeback pre-execution failure"
    session.expected_close_error = error
    try:
        with pytest.raises(RuntimeError, match=error):
            session.worker.wait_native_holding_gil_for_test(failed_ticket, timeout_s=5)
        # Close observes the automatic cancellation but cannot invent an event.
        with pytest.raises(RuntimeError, match="timed out"):
            session.worker.close(timeout_s=0.02, remote_stopped=True)
        state = session.ledger.task_state(parked_ticket)
        assert state["cancelled"] and not state["armed"]
        assert not state["inputs_retired"] and not state["resources_released"]
        assert not session.worker.local_quiescent
        with pytest.raises(RuntimeError, match="retirement stream"):
            session.worker.cancel_native(parked_ticket)
        session.worker.cancel_native(parked_ticket, attention.cuda_stream)
        with pytest.raises(RuntimeError, match="timed out"):
            session.worker.close(timeout_s=0.02, remote_stopped=True)
        assert not consumed.query()
        assert not session.ledger.task_state(parked_ticket)["inputs_retired"]
    finally:
        session.worker.cancel_native(parked_ticket, attention.cuda_stream)
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    with pytest.raises(RuntimeError, match=error):
        session.worker.close(timeout_s=5, remote_stopped=True)
    assert consumed.query() and session.worker.local_quiescent
    assert session.ledger.task_state(failed_ticket)["failed"]
    assert session.ledger.task_state(failed_ticket)["inputs_retired"]
    state = session.ledger.task_state(parked_ticket)
    assert state["cancelled"] and state["inputs_retired"]
    assert not state["started"] and not state["reserved"]
    assert not _s2_result(session, failed_ticket).published
    assert not _s2_result(session, parked_ticket).published
    _s3_assert_unwritten(failed)
    _s3_assert_unwritten(parked)
    _s3_assert_planned_state(failed)
    _s3_assert_planned_state(parked)
    assert session.ledger.snapshot().metrics["committed"] == 0


def test_s3_stopped_planner_allows_retirement_of_failed_unarmed_task(
    s3_native_writeback,
):
    session = s3_native_writeback()
    case = _s3_case(session)
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    session.gates.append(gate)
    attention, release = torch.cuda.Stream(), torch.cuda.Stream()
    attention.wait_stream(torch.cuda.current_stream())
    session.words.wait(attention, gate.data_ptr(), 1)
    consumed = torch.cuda.Event()
    consumed.record(attention)
    session.planner.pause_plans_for_test(True)
    ticket = _s3_submit(case).ticket
    error = "admission worker stopped before plan input reads"
    session.expected_close_error = error
    try:
        session.planner.shutdown()
        with pytest.raises(RuntimeError, match=error):
            session.worker.wait_native_holding_gil_for_test(ticket, timeout_s=5)
        state = session.ledger.task_state(ticket)
        assert state["failed"] and state["plan_delivered"]
        assert not state["armed"] and not state["inputs_retired"]
        assert not state["started"] and not state["reserved"]
        session.worker.cancel_native(ticket, attention.cuda_stream)
        with pytest.raises(RuntimeError, match="timed out"):
            session.worker.close(timeout_s=0.02, remote_stopped=True)
        assert not consumed.query() and not session.worker.local_quiescent
        assert not session.ledger.task_state(ticket)["inputs_retired"]
    finally:
        session.worker.cancel_native(ticket, attention.cuda_stream)
        session.words.write(release, gate.data_ptr(), 1)
        release.synchronize()
    with pytest.raises(RuntimeError, match=error):
        session.worker.close(timeout_s=5, remote_stopped=True)
    assert session.worker.local_quiescent and consumed.query()
    state = session.ledger.task_state(ticket)
    assert state["failed"] and state["inputs_retired"]
    assert not _s2_result(session, ticket).published
    assert session.lru.num_states() == 0
    assert session.ledger.snapshot().metrics["committed"] == 0
    _s3_assert_unwritten(case)


def _s4_run_in_subprocess(scenario, **options):
    import json
    import subprocess

    if not torch.cuda.is_available():
        pytest.skip("S4 lifecycle tests require CUDA")
    if options.get("device_grouping") or scenario == "_s4_legacy_retirement":
        ext = _peer_fetch_ext()
        required = (
            "group_pages_waiter_address"
            if options.get("device_grouping")
            else "writeback_descriptor_bytes"
        )
        if ext is None or not hasattr(ext, required):
            pytest.skip(f"peer-fetch extension lacks {required}")
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["UNIFIED_KV_ADMISSION_WORKERS"] = "1"
    environment["UNIFIED_KV_ADMISSION_GPU_GROUPING"] = str(
        int(options.get("device_grouping", False))
    )
    program = (
        "import json, os, runpy, sys; "
        "scope = runpy.run_path(sys.argv[1]); "
        "assert os.path.realpath(scope['CPP'].__file__) == sys.argv[2], "
        "'S4 child loaded a different native extension'; "
        "scope[sys.argv[3]](**json.loads(sys.argv[4])); "
        "print('S4_CHILD_OK', flush=True)"
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            program,
            str(Path(__file__).resolve()),
            os.path.realpath(CPP.__file__),
            scenario,
            json.dumps(options),
        ],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        try:
            stdout, stderr = process.communicate(timeout=45)
        except subprocess.TimeoutExpired as error:
            pytest.fail(
                f"S4 child {scenario} exceeded 45s; possible native deadlock\n"
                f"stdout={error.stdout!r}\nstderr={error.stderr!r}"
            )
        assert process.returncode == 0, (
            f"S4 child {scenario} exited {process.returncode}\n{stdout}\n{stderr}"
        )
        assert "S4_CHILD_OK" in stdout, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=5)


def _s4_drop_tensor_references(arguments, names, callback):
    import weakref

    references, finalizers = {}, []
    for name in names:
        tensor = arguments.pop(name)
        references[name] = weakref.ref(tensor)
        finalizer = weakref.finalize(tensor, callback, name)
        finalizer.atexit = False
        finalizers.append(finalizer)
    return references, finalizers


def _s4_assert_shutdown_timeout(worker, timeout_s, upper_bound):
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="AdmissionWorker shutdown timed out"):
        worker.shutdown(timeout_s=timeout_s)
    elapsed = time.monotonic() - start
    assert elapsed < upper_bound, (timeout_s, elapsed)
    assert not worker.closed
    assert not worker.local_quiescent
    assert not worker.threads_exited
    return elapsed


def _s4_gated_plan(device_grouping=False, concurrent=False, destroy=False):
    import threading
    import weakref

    torch.accelerator.set_device_index(0)
    group_address = 0
    if device_grouping:
        group_address = _peer_fetch_ext().group_pages_waiter_address()
        assert group_address
    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru, 0, group_address)
    inputs = _native_plan_inputs()
    rejected = _native_plan_inputs()
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    # Warm every grouping ring slot before a gate can block CUDA allocation
    # or lazy kernel loading. Keep the same lane's thread-local buffers.
    for warm_tag in range(1, 5):
        expected = _native_plan_dump(_sync_native_plan(oracle, inputs))
        worker.submit_plan(warm_tag, **inputs)
        assert _native_plan_dump(worker.wait_plan(warm_tag)) == expected
    expected = _native_plan_dump(_sync_native_plan(oracle, inputs))
    tag = 5
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    grouping, release = torch.cuda.Stream(), torch.cuda.Stream()
    words = _S2CudaWords()
    grouping.wait_stream(torch.cuda.current_stream())
    words.wait(grouping, gate.data_ptr(), 1)
    inputs_ready = torch.cuda.Event()
    inputs_ready.record(grouping)
    finalized = []
    threads = []
    try:
        with torch.cuda.stream(grouping):
            worker.submit_plan(tag, **inputs)
        # process() passed cancellation and bound its input stream: shutdown
        # must let grouping finish, rather than cancel before reading inputs.
        worker.wait_plan_input_reads_started_for_test(tag, timeout_s=5)
        references, finalizers = _s4_drop_tensor_references(
            inputs,
            ("page_ids", "remote_pages", "token_to_req", "is_valid"),
            finalized.append,
        )
        del inputs
        assert all(reference() is not None for reference in references.values())
        assert not finalized and all(finalizer.alive for finalizer in finalizers)
        assert worker.has_plan(tag) and worker.plan_completed_count == tag - 1
        assert not inputs_ready.query()

        if concurrent:
            results, errors = {}, []
            finished = [threading.Event(), threading.Event()]

            def close(index, timeout_s, upper_bound):
                try:
                    results[index] = _s4_assert_shutdown_timeout(
                        worker, timeout_s, upper_bound
                    )
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished[index].set()

            first = threading.Thread(target=close, args=(0, 2.0, 3.0))
            threads.append(first)
            first.start()
            worker.wait_shutdown_started_for_test(timeout_s=5)
            assert not finished[0].is_set()
            second = threading.Thread(target=close, args=(1, 0.05, 0.8))
            threads.append(second)
            second.start()
            assert finished[1].wait(timeout=0.8), "second closer exceeded its deadline"
            assert not finished[0].is_set(), "second closer waited for the first closer"
            assert finished[0].wait(timeout=3)
            assert not errors, errors
            assert set(results) == {0, 1}
        else:
            _s4_assert_shutdown_timeout(worker, 0.05, 1.0)

        with pytest.raises(RuntimeError, match="admission worker stopped"):
            worker.submit_plan(tag + 1, **rejected)
        assert not worker.has_plan(tag + 1)
        assert worker.has_plan(tag) and worker.plan_completed_count == tag - 1
        assert not inputs_ready.query() and not finalized
        assert all(reference() is not None for reference in references.values())

        if destroy:
            tid = worker.plan_worker_tid
            thread_path = Path(f"/proc/self/task/{tid}")
            assert tid > 0 and thread_path.exists()
            lru_reference = weakref.ref(lru)
            start = time.monotonic()
            worker = None
            lru = None
            assert time.monotonic() - start < 1.0, "deleter repeated the shutdown wait"
            assert lru_reference() is None, "test retained the Python LRU owner"
            assert thread_path.exists() and not finalized
            assert all(reference() is not None for reference in references.values())
            words.write(release, gate.data_ptr(), 1)
            release.synchronize()
            grouping.synchronize()
            deadline = time.monotonic() + 5
            condition = threading.Event()
            while thread_path.exists() and time.monotonic() < deadline:
                condition.wait(timeout=0.005)
            assert not thread_path.exists(), (
                "quarantined lane did not exit after release"
            )
            # The timed-out deleter quarantines the entire owner, including LRU
            # and unconsumed plan inputs, rather than freeing members under run().
            assert not finalized
            assert all(reference() is not None for reference in references.values())
        else:
            words.write(release, gate.data_ptr(), 1)
            release.synchronize()
            worker.shutdown(timeout_s=5)
            assert worker.closed and worker.local_quiescent and worker.threads_exited
            assert inputs_ready.query() and worker.plan_completed_count == tag
            assert worker.has_plan(tag)
            actual = worker.wait_plan(tag)
            assert _native_plan_dump(actual) == expected
            assert [(item.row_index, item.row_length) for item in actual] == [
                (2, 7),
                (-1, 0),
                (0, 8),
            ]
            assert not worker.has_plan(tag)
            assert sorted(finalized) == sorted(references)
            assert all(reference() is None for reference in references.values())
            assert all(not finalizer.alive for finalizer in finalizers)
    finally:
        words.write(release, gate.data_ptr(), 1)
        release.synchronize()
        grouping.synchronize()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads)
        if worker is not None:
            worker.shutdown(timeout_s=5)


def _s4_thread_tensor_exit(use_pthread_key=False):
    import threading
    import weakref

    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    errors, tids = [], []

    def finalize():
        tids.append(threading.get_native_id())
        entered.set()
        try:
            assert release.wait(timeout=10), "thread finalizer gate was not released"
        except BaseException as error:
            errors.append(error)
        finally:
            returned.set()

    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru)
    tensor = torch.tensor([13], dtype=torch.int32)
    finalizer = weakref.finalize(tensor, finalize)
    finalizer.atexit = False
    worker.set_thread_exit_tensor_for_test(
        tensor, timeout_s=5, use_pthread_key=use_pthread_key
    )
    reference = weakref.ref(tensor)
    del tensor
    try:
        assert reference() is not None and finalizer.alive
        assert not entered.is_set()
        _s4_assert_shutdown_timeout(worker, 0.05, 1.0)
        assert entered.wait(timeout=5), (
            "shutdown did not reach the thread Tensor destructor"
        )
        assert tids[0] != threading.get_native_id()
        assert Path(f"/proc/self/task/{tids[0]}").exists()
        assert not returned.is_set()
        assert not worker.threads_exited and not worker.closed
    finally:
        release.set()
        worker.shutdown(timeout_s=5)
    assert returned.is_set() and not errors, errors
    assert reference() is None and not finalizer.alive
    assert worker.threads_exited and worker.local_quiescent and worker.closed
    # Kernel task removal can lag the clear-child-tid wakeup used by join.
    # This checks eventual removal, independently of the shutdown deadline.
    thread_path = Path(f"/proc/self/task/{tids[0]}")
    deadline = time.monotonic() + 1
    condition = threading.Event()
    while thread_path.exists() and time.monotonic() < deadline:
        condition.wait(timeout=0.001)
    assert not thread_path.exists(), "joined lane still appears in /proc"


def _s4_legacy_retirement(operation):
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.WritebackWorker(lru, 0, capacity=1)
    ext = _peer_fetch_ext()
    case = _native_writeback_case(ext, lru, "s4-retire-first")
    next_case = _native_writeback_case(ext, lru, "s4-retire-next")
    stream = torch.cuda.Stream()
    finalized, errors = [], []

    def finalize(name):
        try:
            observed = (worker.last_submitted, worker.local_quiescent, worker.closed)
            assert observed[0] >= 1
            assert observed[1:] == (False, False)
            finalized.append(name)
        except BaseException as error:
            errors.append((name, error))

    worker.pause_for_test(True)
    try:
        ticket = worker.submit(**case.args)
        references, finalizers = _s4_drop_tensor_references(
            case.args,
            (
                "source_cache",
                "persistent_cache",
                "scratch_cache",
                "table_cpu",
                "table_gpu",
            ),
            finalize,
        )
        # Only the native Job owns these Python Tensor wrappers. Backing
        # storage is kept for byte checks, but does not own its view wrappers.
        assert not finalized and not errors
        assert all(reference() is not None for reference in references.values())
        assert all(finalizer.alive for finalizer in finalizers)
        worker.wait_host_done_holding_gil_for_test(ticket, timeout_s=5)
        torch.accelerator.synchronize()
        assert not finalized and not errors, (finalized, errors)
        if operation == "drain":
            worker.drain(ticket, timeout_s=5)
        elif operation == "wait_on_stream":
            worker.wait_on_stream(stream.cuda_stream, ticket, timeout_s=5)
            stream.synchronize()
        else:
            assert operation == "capacity_submit"
            second = worker.submit(**next_case.args)
            assert second == ticket + 1
        assert not errors, errors
        assert sorted(finalized) == sorted(references)
        assert all(reference() is None for reference in references.values())
        assert all(not finalizer.alive for finalizer in finalizers)
        _assert_native_writeback(case)
    finally:
        worker.pause_for_test(False)
        worker.close(timeout_s=5)
    assert not errors, errors
    assert worker.local_quiescent and worker.closed
    if operation == "capacity_submit":
        _assert_native_writeback(next_case)


@pytest.mark.parametrize("device_grouping", [False, True])
def test_s4_shutdown_timeout_preserves_active_grouping_inputs(device_grouping):
    _s4_run_in_subprocess("_s4_gated_plan", device_grouping=device_grouping)


@pytest.mark.parametrize("device_grouping", [False, True])
def test_s4_concurrent_shutdown_callers_have_independent_deadlines(device_grouping):
    _s4_run_in_subprocess(
        "_s4_gated_plan", device_grouping=device_grouping, concurrent=True
    )


@pytest.mark.parametrize("device_grouping", [False, True])
def test_s4_timed_out_deleter_keeps_the_complete_native_owner(device_grouping):
    _s4_run_in_subprocess(
        "_s4_gated_plan", device_grouping=device_grouping, destroy=True
    )


@pytest.mark.parametrize("use_pthread_key", [False, True], ids=["tls", "pthread-key"])
def test_s4_shutdown_waits_for_real_thread_tensor_destruction(use_pthread_key):
    _s4_run_in_subprocess("_s4_thread_tensor_exit", use_pthread_key=use_pthread_key)


@pytest.mark.parametrize("operation", ["drain", "wait_on_stream", "capacity_submit"])
def test_s4_legacy_tensor_finalizers_can_reenter_worker_getters(operation):
    _s4_run_in_subprocess("_s4_legacy_retirement", operation=operation)


@pytest.fixture
def s4_adapter(s3_native_writeback, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    sessions = []

    def create(fresh=False, **kwargs):
        session = s3_native_writeback(bind=False, **kwargs)
        scratch = replacement.ReplacementScratchArena(
            num_slots=session.scratch.size(0),
            storage_block_size=2,
            payload_width=584,
            buffer=session.scratch,
        )
        coordinator = replacement.PendingRemapCoordinator(scratch)
        owner = SimpleNamespace(
            _native_writeback_ledger=session.ledger,
            _closed=False,
            ready=True,
            _writeback_descriptor_ptr=session.descriptors.data_ptr(),
            writeback_descriptor_slots=2,
            _ext=SimpleNamespace(
                writeback_descriptor_bytes=lambda: session.descriptor_bytes,
                view_bytes=Mock(return_value=session.descriptors),
            ),
        )
        coordinator._native_writeback_ledger = session.ledger
        coordinator._native_writeback_session = owner
        scratch._native_writeback_ledger = session.ledger
        scratch._free_slots.clear()
        worker = NativeCopyWorker()
        if fresh:
            session.worker.close(timeout_s=5)
        else:
            # Reuse the fixture's only native executor; binding itself is real.
            worker._native, worker._lru, worker._device = session.worker, session.lru, 0
        worker.bind_session(owner, coordinator, session.lru, 0)
        session.worker = worker._native
        session.adapter, session.owner, session.coordinator = worker, owner, coordinator
        sessions.append(session)
        return session

    yield create
    for session in sessions:
        # The adapter may have consumed terminal results already. Leave only
        # live native tickets for the underlying fixture's cancellation cleanup.
        live = set(session.adapter._native_tasks)
        live.update(batch.ticket.sequence for batch in session.ledger.results())
        session.s3_jobs = {
            seq: job for seq, job in session.s3_jobs.items() if seq in live
        }


def _s4_metadata(case):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.archive import ArchiveSourceMirror
    from vllm.v1.unified_kv.replacement import register_archive_source

    spec = case.spec
    requests, indices, archives = {}, {}, {}
    lengths = torch.zeros(spec.table_cpu.size(0), dtype=torch.int32)
    for rid, generation, index, length in zip(
        spec.request_ids,
        spec.request_generations,
        spec.row_indices,
        spec.row_lens,
        strict=True,
    ):
        row = spec.table_cpu[index, :length].tolist()
        requests[rid] = SimpleNamespace(request_generation=generation, block_ids=[row])
        indices[rid], lengths[index] = index, length
        archives[rid] = ArchiveSourceMirror(
            request_generation=generation,
            handoff_epoch=1,
            producer_pages_by_layer={
                spec.layer_name: tuple(
                    100 + page if block < 0 else -1 for page, block in enumerate(row)
                ),
            },
            conserve_pool=True,
        )
        register_archive_source(rid, archives[rid])
    metadata = SimpleNamespace(
        unified_kv_mirror_requests=requests,
        unified_kv_row_index_map=indices,
        unified_kv_block_table_row_lens=lengths,
        unified_kv_block_table_cpu=spec.table_cpu,
        unified_kv_block_table_gpu=case.table_gpu,
    )
    case.metadata, case.archives = metadata, archives
    return metadata


def _s4_adapter_submit(case, planned=True, metadata=None):
    session = case.session
    stream = torch.cuda.current_stream().cuda_stream
    args = dict(
        spec=case.spec,
        table_gpu=case.table_gpu,
        metadata=_s4_metadata(case) if metadata is None else metadata,
        stream=stream,
        timeout_s=5,
    )
    if planned:
        task = session.adapter.submit_plan(
            **args,
            plan=case.plan_spec,
            planner=session.planner,
        )
    else:
        task = session.adapter.submit_plans(
            **args,
            plans=case.plans,
            absolute_source_slots=[] if case.spec.compact_slots else case.source_slots,
        )
    session.s3_jobs[task.ticket.sequence] = (task.ticket, torch.cuda.current_stream())
    return task


def _s4_adapter_finish(case, task, retired=False):
    """Finish one record the way a step boundary does.

    ``retired`` is for the few callers that already retired this record
    themselves; everyone else asserts that waiting left it alone.
    """
    session = case.session
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, task.ticket)
    if batch.remaps:
        _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.adapter.wait((task,), phase="terminal", timeout_s=5)
    # Waiting does not retire the record: nothing between layers reads what
    # retiring produces, so it would only add a round trip per layer. The step
    # boundary retires, and that is what this stands in for.
    if not retired:
        assert not task.terminal_consumed
    session.adapter.release_finished()
    assert task.terminal_consumed
    return batch


def test_s4_adapter_real_predecessor_waits_for_host_not_gpu(s4_adapter, monkeypatch):
    session = s4_adapter(capacity=2, slots=4)
    first = _s3_case(session)
    following = _s3_case(session, layer=LAYER_B, empty=True)
    following.spec.table_cpu = first.spec.table_cpu
    first_metadata = _s4_metadata(first)
    next_metadata = _s4_metadata(following)
    session.planner.pause_plans_for_test(True)
    session.worker.pause_gpu_retirement_for_test(True)
    first_task = _s4_adapter_submit(first, metadata=first_metadata)
    session.adapter.arm(first_task, torch.cuda.current_stream().cuda_stream)
    original_wait = session.adapter.wait
    waits = []

    def wait(tasks=None, *, phase="gpu_retired", timeout_s=30.0):
        assert tuple(tasks) == (first_task,)
        assert phase == "host_enqueued"
        waits.append(phase)
        session.planner.pause_plans_for_test(False)
        original_wait(tasks, phase=phase, timeout_s=timeout_s)
        assert not session.ledger.task_state(first_task.ticket)["gpu_retired"]

    monkeypatch.setattr(session.adapter, "wait", wait)
    try:
        next_task = _s4_adapter_submit(following, metadata=next_metadata)
        assert waits == ["host_enqueued"]
        assert session.ledger.block_rows(next_task.ticket) == [
            first.spec.table_cpu[2, :6].tolist()
        ]
        assert session.ledger.block_rows(next_task.ticket) != first.rows
        session.adapter.arm(next_task, torch.cuda.current_stream().cuda_stream)
    finally:
        monkeypatch.setattr(session.adapter, "wait", original_wait)
        session.planner.pause_plans_for_test(False)
        session.worker.pause_gpu_retirement_for_test(False)
    _s4_adapter_finish(first, first_task)
    session.adapter.wait((next_task,), phase="terminal", timeout_s=5)
    assert next_task.terminal_consumed


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("device_grouping", [False, True])
def test_s4_adapter_planner_to_mirrors_without_python_plan(
    s4_adapter,
    padding,
    device_grouping,
):
    session = s4_adapter(slots=4, device_grouping=device_grouping)
    case = _s3_case(session, padding=padding)
    session.planner.pause_plans_for_test(True)
    task = _s4_adapter_submit(case)
    assert session.coordinator.pending_request_ids == frozenset(case.spec.request_ids)
    assert session.coordinator.has_pending
    assert session.coordinator._pending == {}
    assert session.coordinator._descriptor_keys == {}
    state = session.ledger.task_state(task.ticket)
    assert not state["armed"] and not state["plan_ready"]
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.planner.pause_plans_for_test(False)
    session.worker.wait_native_holding_gil_for_test(
        task.ticket,
        phase="gpu_retired",
        timeout_s=5,
    )
    batch = _s2_result(session, task.ticket)
    session.adapter.drain(timeout_s=5)
    _s3_assert_case(case, batch)
    # Draining does not retire records; a step boundary does, and the Python
    # lists below are only required to be right by then.
    session.adapter.release_finished()
    for rid, row_index in zip(
        case.spec.request_ids,
        case.spec.row_indices,
        strict=True,
    ):
        request = case.metadata.unified_kv_mirror_requests[rid]
        assert request.block_ids[0] == case.spec.table_cpu[row_index, :6].tolist()
        assert case.archives[rid].valid
    replayed = _s2_result(session, task.ticket)
    assert replayed.request_applied == replayed.archive_applied == len(batch.remaps)
    assert session.coordinator.has_pending  # ACK is still withheld.
    _s4_adapter_finish(case, task)
    assert not session.coordinator.has_pending
    assert not session.adapter._native_tasks
    session.adapter.wait((task,), phase="terminal", timeout_s=0)


def test_s4_adapter_compact_and_absolute_share_one_authority(s4_adapter):
    session = s4_adapter(slots=4, capacity=2)
    compact = _s3_case(session)
    first = _s4_adapter_submit(compact)
    session.adapter.arm(first, torch.cuda.current_stream().cuda_stream)
    _s4_adapter_finish(compact, first)
    absolute = _s2_case(session, compact=False)
    second = _s4_adapter_submit(absolute, planned=False)
    batch = _s4_adapter_finish(absolute, second)
    assert batch.source_slots == absolute.source_slots
    _s2_assert_case(absolute)
    assert second.ticket.incarnation == first.ticket.incarnation
    assert batch.writeback_seq == 2
    assert session.coordinator.scratch.free_slots == 4
    assert session.ledger.snapshot().metrics["committed"] == 4
    assert not session.coordinator._transactions


def test_s4_adapter_wait_does_not_skip_an_unarmed_hole(s4_adapter):
    session = s4_adapter(slots=4, capacity=2)
    first_case = _s3_case(session)
    second_case = _s3_case(session, layer=LAYER_B)
    first = _s4_adapter_submit(first_case)
    second = _s4_adapter_submit(second_case)
    session.adapter.arm(second, torch.cuda.current_stream().cuda_stream)
    second_batch = _s4_adapter_finish(second_case, second)
    assert not first.terminal_consumed
    with pytest.raises(RuntimeError, match="still needs arm"):
        session.adapter.drain(timeout_s=0)
    session.adapter.arm(first, torch.cuda.current_stream().cuda_stream)
    first_batch = _s4_adapter_finish(first_case, first)
    assert second_batch.order < first_batch.order
    assert not session.coordinator.has_pending


def test_s4_adapter_capacity_one_replays_before_accepting(s4_adapter):
    session = s4_adapter(completions=1)
    first_case = _s3_case(session)
    first = _s4_adapter_submit(first_case)
    session.adapter.arm(first, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(first.ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, first.ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native(first.ticket, phase="terminal", timeout_s=5)
    assert not first.terminal_consumed
    second_case = _s3_case(session)
    second = _s4_adapter_submit(second_case)
    assert first.terminal_consumed
    session.adapter.arm(second, torch.cuda.current_stream().cuda_stream)
    _s4_adapter_finish(second_case, second)
    assert not session.coordinator.has_pending


def test_s4_adapter_capacity_wait_cannot_wait_for_its_own_arm(s4_adapter):
    session = s4_adapter(completions=1)
    first = _s4_adapter_submit(_s3_case(session))
    with pytest.raises(RuntimeError, match="still needs arm"):
        _s4_adapter_submit(_s3_case(session, layer=LAYER_B))
    assert session.ledger.snapshot().queued_jobs == 1
    session.adapter.cancel(first, torch.cuda.current_stream().cuda_stream)
    session.adapter.wait((first,), phase="terminal", timeout_s=5)
    session.adapter.release_finished()
    assert first.terminal_consumed and not session.coordinator.has_pending


@pytest.mark.parametrize(
    ("directory", "replay"), [(False, False), (False, True), (True, False)]
)
def test_s4_adapter_retirement_lands_rows_only_where_read(
    s4_adapter,
    monkeypatch,
    directory,
    replay,
):
    """Retiring writes the Python list only when something reads it back.

    A registered producer-location directory needs every swap, so retiring
    walks the remaps and the list follows them. Without one nothing reads the
    list until the request leaves the batch, and that departure snapshots the
    table; retiring then leaves the list alone unless mirror replay asks for
    the per-step refresh, which re-reads the whole row. Whichever path writes
    the list must land exactly the row the executor left behind.
    """
    from vllm.v1.unified_kv import replacement, writeback_worker

    monkeypatch.setattr(writeback_worker, "_MIRROR_REPLAY", replay)
    session = s4_adapter(slots=4, capacity=2)
    case = _s3_case(session)
    metadata = _s4_metadata(case)
    rid, row_index = case.spec.request_ids[0], case.spec.row_indices[0]
    before = list(metadata.unified_kv_mirror_requests[rid].block_ids[0])
    if not directory:
        # Nobody is tracking peer locations, so retirement takes the row path.
        monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    swaps = []
    monkeypatch.setattr(
        replacement,
        "publish_archive_swaps",
        lambda keys, sequence: swaps.extend(keys),
    )

    task = _s4_adapter_submit(case, metadata=metadata)
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, task.ticket)
    assert len(batch.remaps) == 2
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.adapter.wait((task,), phase="terminal", timeout_s=5)

    row = metadata.unified_kv_mirror_requests[rid].block_ids[0]
    # The executor wrote the table without the GIL, so the list still trails.
    assert row == before
    assert row != case.spec.table_cpu[row_index, :6].tolist()

    session.adapter.release_finished()
    assert task.terminal_consumed and not session.adapter._native_tasks
    if directory or replay:
        assert row == case.spec.table_cpu[row_index, :6].tolist()
        assert row != before
    else:
        assert row == before
    # Only a registered directory is told the swaps one at a time.
    assert bool(swaps) is directory


def test_s4_adapter_replay_retains_independent_confirmed_prefixes(
    s4_adapter,
    monkeypatch,
):
    from vllm.v1.unified_kv import replacement

    session = s4_adapter()
    case = _s3_case(session)
    task = _s4_adapter_submit(case)
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    publish = replacement.publish_archive_swaps
    calls = []

    def fail_second(keys, sequence):
        if len(calls) == 1:
            raise RuntimeError("archive unavailable")
        publish(keys, sequence)
        calls.append(tuple(keys))

    monkeypatch.setattr(replacement, "publish_archive_swaps", fail_second)
    with pytest.raises(RuntimeError, match="archive unavailable"):
        session.adapter.reap()
    batch = _s2_result(session, task.ticket)
    assert batch.request_applied == 2 and batch.archive_applied == 1
    request = case.metadata.unified_kv_mirror_requests[case.spec.request_ids[0]]
    row = list(request.block_ids[0])
    with pytest.raises(RuntimeError, match="replay failed"):
        session.adapter.reap()
    assert len(calls) == 1 and request.block_ids[0] == row

    def resume(keys, sequence):
        publish(keys, sequence)
        calls.append(tuple(keys))

    monkeypatch.setattr(replacement, "publish_archive_swaps", resume)
    # Recovery is test-only: production keeps the fault latched. The durable
    # cursors must still be enough to avoid reapplying either successful prefix.
    session.adapter._failure = None
    session.adapter.reap()
    assert len(calls) == 2 and calls[0] != calls[1]
    assert request.block_ids[0] == row
    _s4_adapter_finish(case, task)


def test_s4_adapter_recovers_unreturned_cancelled_ticket(s4_adapter):
    session = s4_adapter()
    case = _s3_case(session)
    metadata = _s4_metadata(case)

    def accept_then_cancel():
        submission = _s3_submit(case)
        assert submission.status == "accepted"
        session.worker.cancel_native(
            submission.ticket,
            torch.cuda.current_stream().cuda_stream,
        )
        raise RuntimeError("submission failed after registration")

    with pytest.raises(RuntimeError, match="submission failed after registration"):
        session.adapter._submit_ledger(case.spec, metadata, accept_then_cancel, 5)
    owner = session.adapter._submission_owner
    assert owner is not None and owner.ticket is None
    assert session.adapter._closing and not session.adapter._native_tasks
    (batch,) = session.ledger.results()
    assert batch.cancelled and not batch.remaps
    session.worker.wait_native(batch.ticket, phase="terminal", timeout_s=5)
    session.adapter.reap()
    assert owner.ticket.sequence == batch.ticket.sequence
    assert owner.terminal_consumed
    assert session.adapter._submission_owner is None
    assert not session.adapter._native_tasks and not session.coordinator.has_pending
    assert session.ledger.results() == []
    assert (
        case.metadata.unified_kv_mirror_requests[case.spec.request_ids[0]].block_ids[0]
        == case.rows[0]
    )
    session.adapter.close(timeout_s=5, remote_stopped=True)
    assert session.adapter._closed and session.ledger.snapshot().closed


@pytest.mark.parametrize("failure_boundary", ["call", "ticket_conversion"])
def test_s4_adapter_recovers_unreturned_published_ticket(
    s4_adapter,
    failure_boundary,
    monkeypatch,
):
    from vllm.v1.unified_kv import replacement

    session = s4_adapter()
    case = _s3_case(session)
    metadata = _s4_metadata(case)
    error = "accepted submission could not return its ticket"

    class FailedTicketConversion:
        status = "accepted"

        @property
        def ticket(self):
            raise RuntimeError(error)

    def accept_then_fail():
        submission = _s3_submit(case)
        assert submission.status == "accepted"
        _s3_arm(session, submission.ticket)
        session.worker.wait_native(submission.ticket, phase="gpu_retired", timeout_s=5)
        if failure_boundary == "call":
            raise RuntimeError(error)
        return FailedTicketConversion()

    with pytest.raises(RuntimeError, match=error):
        session.adapter._submit_ledger(case.spec, metadata, accept_then_fail, 5)
    owner = session.adapter._submission_owner
    assert owner is not None and owner.ticket is None
    assert session.adapter._closing and not session.adapter._native_tasks
    (batch,) = session.ledger.results()
    assert batch.published and len(batch.remaps) == 2
    assert batch.request_applied == batch.archive_applied == 0
    publish = replacement.publish_archive_swaps
    calls = []

    def record(keys, sequence):
        publish(keys, sequence)
        calls.extend(keys)

    monkeypatch.setattr(replacement, "publish_archive_swaps", record)
    session.adapter.reap()
    assert owner.ticket.sequence == batch.ticket.sequence
    assert session.adapter._native_tasks[batch.ticket.sequence] is owner
    assert session.adapter._submission_owner is None
    replayed = _s2_result(session, batch.ticket)
    assert replayed.request_applied == replayed.archive_applied == 2
    row = metadata.unified_kv_mirror_requests[case.spec.request_ids[0]].block_ids[0]
    assert row == case.spec.table_cpu[2, :6].tolist()
    _s3_assert_case(case, batch)
    session.adapter.reap()
    assert len(calls) == 2 and calls[0] != calls[1]
    with pytest.raises(RuntimeError, match="not accepting"):
        session.adapter._submit_ledger(case.spec, metadata, accept_then_fail, 5)
    # The explicit reap above already retired this record.
    _s4_adapter_finish(case, owner, retired=True)
    assert len(calls) == 2 and not session.adapter._native_tasks
    session.adapter.close(timeout_s=5, remote_stopped=True)
    assert session.adapter._closed and session.ledger.snapshot().closed


@pytest.mark.parametrize("fault_count", [1, 2])
def test_s4_adapter_native_fault_replays_all_published_batches(
    s4_adapter,
    fault_count,
    monkeypatch,
):
    from vllm.v1.unified_kv import replacement

    session = s4_adapter(slots=4, capacity=2)
    cases = [_s3_case(session), _s3_case(session, layer=LAYER_B)]
    tasks = [_s4_adapter_submit(case) for case in cases]
    for task in tasks:
        session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
        session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    before = session.ledger.snapshot()
    batches = session.ledger.results()
    assert len(batches) == 2 and batches[0].order < batches[1].order
    assert all(batch.published and len(batch.remaps) == 2 for batch in batches)
    assert all(batch.request_applied == batch.archive_applied == 0 for batch in batches)
    error = "ACK mismatch or fault"
    session.expected_close_error = error
    for index, batch in enumerate(batches):
        failed = index < fault_count
        _s2_ack(
            session,
            batch.descriptor_slot,
            batch.writeback_seq,
            fault=int(failed),
        ).synchronize()
        if failed:
            # The second wait can see the first fault before its ACK is read.
            # Closing below retires the status stream and proves both were read.
            with pytest.raises(RuntimeError, match=error):
                session.worker.wait_native(batch.ticket, phase="terminal", timeout_s=5)
    with pytest.raises(RuntimeError, match=error):
        session.worker.close(timeout_s=5, remote_stopped=True)
    assert [batch.failed for batch in session.ledger.results()] == [
        index < fault_count for index in range(2)
    ]
    publish = replacement.publish_archive_swaps
    calls = []

    def record(keys, sequence):
        publish(keys, sequence)
        calls.extend(keys)

    monkeypatch.setattr(replacement, "publish_archive_swaps", record)
    first_error = session.ledger.results()[0].error
    with pytest.raises(RuntimeError, match=error) as raised:
        session.adapter.reap()
    assert str(raised.value) == first_error
    assert session.adapter._failure is raised.value
    replayed = session.ledger.results()
    assert len(replayed) == fault_count
    assert all(
        batch.request_applied == batch.archive_applied == 2 for batch in replayed
    )
    assert len(calls) == len(set(calls)) == 4
    for case, batch in zip(cases, batches, strict=True):
        rid = case.spec.request_ids[0]
        row = case.metadata.unified_kv_mirror_requests[rid].block_ids[0]
        assert row == case.spec.table_cpu[2, :6].tolist()
        archive = case.archives[rid].snapshot()[case.spec.layer_name]
        assert row == case.table_gpu[2, :6].cpu().tolist()
        for remap, slot in zip(batch.remaps, batch.source_slots, strict=True):
            assert row[remap.victim_logical_page_id] == -1
            assert row[remap.logical_page_id] == remap.target_block_id
            assert archive[remap.victim_logical_page_id] == 100 + remap.logical_page_id
            assert archive[remap.logical_page_id] == -1
            assert torch.equal(
                case.spec.persistent_cache[remap.target_block_id],
                case.spec.source_cache[slot],
            )
    with pytest.raises(RuntimeError, match="replay failed"):
        session.adapter.reap()
    assert len(calls) == 4
    after = session.ledger.snapshot()
    assert before.free_scratch_slots == 0 and before.metrics["pending"] == 4
    assert after.free_scratch_slots == 4 - 2 * fault_count
    assert after.metrics["pending"] == 2 * fault_count
    assert after.descriptors == {
        key: value for key, value in before.descriptors.items() if key[0] < fault_count
    }
    assert [task.terminal_consumed for task in tasks] == [
        index >= fault_count for index in range(2)
    ]
    assert len(session.adapter._native_tasks) == fault_count


@pytest.fixture
def s4_lifecycle(s4_adapter, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )
    from vllm.v1.unified_kv import (
        replacement,
        staging_provider,
        warm_pins,
        writeback_worker,
    )

    monkeypatch.setattr(replacement, "_ACTIVE_COORDINATORS", [])
    monkeypatch.setattr(warm_pins, "_PINS", {})
    monkeypatch.setattr(warm_pins, "_BY_GROUP", {})
    monkeypatch.setattr(warm_pins, "_KEYS", {})
    providers = []
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", providers)

    def create(archive=True):
        session = s4_adapter(fresh=True)
        monkeypatch.setattr(writeback_worker, "_WORKER", session.adapter)
        replacement.register_pending_coordinator(session.coordinator)
        session.owner.poll_writeback_completions = Mock(
            side_effect=AssertionError("Python must not poll native ACKs"),
        )
        case = _s3_case(session)
        _s4_metadata(case)
        provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
        provider._pending_remap_coordinator = session.coordinator
        provider._peer_fetch = session.owner
        producer_ids = dict(
            zip(
                case.spec.request_ids,
                case.spec.producer_ids,
                strict=True,
            )
        )
        provider._peer_fetch_request_id_host = producer_ids.get
        provider._pending_descriptor_keys = {}
        providers.append(provider)
        rid, generation = case.spec.request_ids[0], case.spec.request_generations[0]
        connector = object.__new__(NixlPullConnectorWorker)
        connector.shutdown = Mock()
        connector._archive = SimpleNamespace() if archive else None
        connector._archive_holds_request = Mock(return_value=False)
        connector._archive_mirrors = case.archives
        connector._peer_fetch_negotiator = SimpleNamespace(retire_request_owner=Mock())
        connector._pending_warm_releases = {
            rid: dict(
                prefill_request_id=71,
                producer_request_id="producer-request",
                request_generation=generation,
                handoff_epoch=1,
                pages_by_group={0: (2,)},
            )
        }
        connector._warm_release_sent = {rid}
        connector._warm_ack_owner_conflicts = set()
        warm_pins.register_warm_pins(rid, generation, {0: (2,)})
        connector.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=(case.spec.layer_name,))],
        )
        connector._unified_kv_conserve_pool = True
        connector.world_size = 1
        connector._demand_terminal_pending = {rid}
        connector._demand_terminal_notified = {}
        connector._demand_terminal_deadlines = {}
        connector._demand_terminal_drain_reported = set()
        connector._recving_transfers = {}
        connector._demand_fetch_requests = {
            rid: SimpleNamespace(
                remote=SimpleNamespace(
                    engine_id="producer",
                    request_id="producer-request",
                    prefill_request_id=71,
                )
            )
        }
        connector.tp_mappings = {"producer": SimpleNamespace(all_source_ranks=[0])}
        connector._remote_agents = {"producer": {0: "agent-0"}}
        connector.nixl_wrapper = SimpleNamespace(send_notif=Mock())
        connector.xfer_stats = SimpleNamespace(record_failed_notification=Mock())
        case.provider, case.connector = provider, connector
        return case

    return create


def _s4_pipeline_submit(case, compact=True, prebuild=False):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm.forward_context import override_forward_context
    from vllm.v1.unified_kv.replacement import _ARCHIVE_SOURCE_MIRRORS
    from vllm.v1.unified_kv.warm_pins import warm_pin_snapshot
    from vllm.v1.unified_kv.worker_placement import (
        AdmissionPipeline,
        _PreparedWritebackLayer,
    )

    session, spec, plan = case.session, case.spec, case.plan_spec
    pipeline = object.__new__(AdmissionPipeline)
    pipeline._worker, pipeline.worker_lru = session.planner, session.lru
    pipeline._pending, pipeline._plan_ticket = {}, None
    pipeline._parked = {}
    pipeline._plan_only = False
    # Retirement now releases the staging partition, so the case records the
    # releases and their ordering against arm(). It must take the
    # bookkeeping-only release: retirement has already waited out the device
    # readers, so recording and syncing a fresh main-stream event would drain
    # the layer's attention too.
    case.released = []
    case.provider.release_after_host_sync = case.released.append

    def _no_stream_release(prepared):
        raise AssertionError(
            "retirement must not host-synchronize a fresh main-stream event"
        )

    case.provider.release_after_current_stream = _no_stream_release
    prepared = SimpleNamespace(
        compact_slots=compact,
        staging_slot_base=spec.staging_slot_base,
        staging_slot_count=spec.staging_slot_count,
        staging_cache=spec.source_cache,
        staging_partition=plan.staging_partition,
        fetch_seq=spec.required_fetch_seq,
        admission_plan_discard=None,
        released=False,
        resolve_page_slots=lambda: [
            (
                SimpleNamespace(
                    request_id=remap.request_id,
                    request_generation=remap.request_generation,
                    logical_page_id=remap.logical_page_id,
                ),
                source,
            )
            for remap, source in zip(
                case.expected_remaps,
                case.source_slots,
                strict=True,
            )
        ],
    )
    ids, generations, prompts, steps = ([None] * plan.num_requests for _ in range(4))
    for i, ordinal in enumerate(plan.request_ordinals):
        ids[ordinal] = spec.request_ids[i]
        generations[ordinal] = spec.request_generations[i]
        prompts[ordinal], steps[ordinal] = plan.prompt_lens[i], plan.access_steps[i]
    case.pipeline, case.prepared = pipeline, prepared
    persistent_cache = spec.persistent_cache
    entry = None
    scope = nullcontext()
    if prebuild:
        assert compact
        session.adapter.bind_session(
            session.owner,
            session.coordinator,
            session.lru,
            persistent_cache.device.index,
        )
        revision, pins = warm_pin_snapshot()
        ((native, shared),) = CPP.prepare_writeback_step(
            spec.request_ids,
            spec.request_generations,
            spec.producer_ids,
            plan.request_ordinals,
            plan.prompt_lens,
            plan.access_steps,
            plan.num_requests,
            case.metadata.unified_kv_mirror_requests,
            case.metadata.unified_kv_row_index_map,
            _ARCHIVE_SOURCE_MIRRORS,
            pins,
            [
                (
                    spec.layer_name,
                    spec.group_idx,
                    plan.tokens_per_page,
                    spec.table_cpu,
                    case.table_gpu,
                    case.metadata.unified_kv_block_table_row_lens,
                    persistent_cache,
                )
            ],
        )
        entry = _PreparedWritebackLayer(
            spec.layer_name,
            spec.group_idx,
            native,
            shared,
            case.metadata,
            case.provider,
            persistent_cache,
            pipeline,
            session.adapter,
            session.owner,
            session.ledger,
            session.ledger.incarnation,
            revision,
            (ids, generations, prompts, steps),
        )
        token = object()
        scope = override_forward_context(
            SimpleNamespace(
                _unified_kv_step_token=token,
                additional_kwargs={
                    "unified_kv_prepared_writeback": (token, {spec.layer_name: entry}),
                },
            )
        )
        case.step_entry = entry
    with scope:
        ticket = pipeline.submit_writeback(
            prepared=prepared,
            provider=case.provider,
            writeback_worker=session.adapter,
            metadata=case.metadata,
            persistent_kv_cache=persistent_cache,
            page_ids=plan.page_ids,
            remote_pages=plan.remote_pages,
            token_to_req=plan.token_to_req,
            is_valid=plan.is_valid,
            layer_name=spec.layer_name,
            group_idx=spec.group_idx,
            request_ids=ids,
            request_generations=generations,
            prompt_lens=prompts,
            access_steps=steps,
            tokens_per_page=plan.tokens_per_page,
            num_requests=plan.num_requests,
            block_table_cpu=spec.table_cpu,
            block_table_row_lens=case.metadata.unified_kv_block_table_row_lens,
            row_index_map=case.metadata.unified_kv_row_index_map,
            prepared_step=entry,
        )
    # These helpers stand in for the model thread and inspect the registered
    # task immediately, so join the possibly async submission up front; arm
    # and discard still exercise their own join paths on a joined ticket.
    ticket._join_pending_submit()
    if compact:
        session.s3_jobs[ticket.task.ticket.sequence] = (
            ticket.task.ticket,
            torch.cuda.current_stream(),
        )
    return ticket


@pytest.mark.parametrize("compact", [False, True])
def test_s4_lifecycle_pipeline_binds_and_retires_prepared_inputs(s4_lifecycle, compact):
    case = s4_lifecycle()
    session = case.session
    ticket = _s4_pipeline_submit(case, compact)
    assert case.prepared.admission_plan_discard == ticket.discard
    assert case.pipeline.has_pending
    if compact:
        with pytest.raises(RuntimeError, match="still in use"):
            ticket.finish()
    ticket.arm(timeout_s=5)
    # S5 contract: arming no longer retires. The task keeps its prepared
    # inputs and its staging partition until the boundary that reuses that
    # partition, so the guard stays armed and nothing is released yet.
    assert case.prepared.admission_plan_discard == ticket.discard
    assert case.pipeline.has_pending
    assert case.released == []
    # The submission guard reads _plan_ticket; parking clears it, so the next
    # layer can submit while this one is still in flight.
    assert case.pipeline._plan_ticket is None
    case.pipeline.retire_staging_partition(case.prepared.staging_partition)
    assert case.prepared.admission_plan_discard is None
    assert not case.pipeline.has_pending
    assert case.released == [case.prepared]
    batch = _s2_result(session, ticket.task.ticket)
    assert len(batch.remaps) == 2
    # Retiring the partition is a layer-local action and does not retire the
    # record, so stand in for the step boundary before reading either mirror.
    session.adapter.release_finished()
    batch = _s2_result(session, ticket.task.ticket)
    assert batch.request_applied == batch.archive_applied == 2
    assert session.coordinator.has_pending
    request = case.metadata.unified_kv_mirror_requests[case.spec.request_ids[0]]
    assert request.block_ids[0] == case.spec.table_cpu[2, :6].tolist()
    _s4_adapter_finish(case, ticket.task, retired=True)
    session.owner.poll_writeback_completions.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
def test_s4_step_prepared_native_submission_lifecycle(s4_lifecycle, cancel):
    case = s4_lifecycle()
    ticket = _s4_pipeline_submit(case, prebuild=True)
    assert ticket.task.rows is case.step_entry.shared_rows[0]
    assert case.prepared.admission_plan_discard == ticket.discard
    if cancel:
        ticket.discard()
        assert case.released == []
        assert case.prepared.admission_plan_discard is None
        case.session.adapter.reap()
    else:
        ticket.arm()
        assert case.released == []
        case.pipeline.retire_parked_writebacks()
        assert case.released == [case.prepared]
        _s4_adapter_finish(case, ticket.task, retired=True)
    assert case.prepared.admission_plan_discard is None


def test_s4_lifecycle_step_boundary_retires_deferred_writebacks(s4_lifecycle):
    # A trailing layer's writeback is parked with no later fetch to reuse its
    # partition; the step boundary must retire and release it.
    case = s4_lifecycle()
    ticket = _s4_pipeline_submit(case)
    ticket.arm(timeout_s=5)
    assert case.pipeline.has_pending and case.released == []
    case.pipeline.retire_parked_writebacks()
    assert not case.pipeline.has_pending
    assert case.prepared.admission_plan_discard is None
    assert case.released == [case.prepared]


@pytest.mark.parametrize("compact", [False, True])
def test_s4_lifecycle_submit_waits_before_python_row_reads_only(
    s4_lifecycle,
    monkeypatch,
    compact,
):
    # Native planning checks dependencies before its own row snapshot. Only
    # the Python planner reads rows before submission and needs an early wait.
    case = s4_lifecycle()
    worker_type = type(case.session.adapter)
    original = worker_type.wait
    phases = []

    def spy(self, tasks=None, *, phase="gpu_retired", timeout_s=30.0):
        phases.append(phase)
        return original(self, tasks, phase=phase, timeout_s=timeout_s)

    monkeypatch.setattr(worker_type, "wait", spy)
    ticket = _s4_pipeline_submit(case, compact=compact)
    assert phases == ([] if compact else ["host_enqueued"])
    ticket.arm(timeout_s=5)
    case.pipeline.retire_parked_writebacks()
    _s4_adapter_finish(case, ticket.task)


def test_s4_lifecycle_prepared_cancel_waits_for_planner_inputs(s4_lifecycle):
    case = s4_lifecycle()
    ticket = _s4_pipeline_submit(case)
    ticket.discard()
    assert not case.pipeline.has_pending
    assert case.prepared.admission_plan_discard is None
    # The abort path owns the arena: cancellation must not release it too.
    assert case.released == []
    case.session.adapter.release_finished()
    assert ticket.task.terminal_consumed
    _s3_assert_unwritten(case)


@pytest.mark.parametrize("archive", [False, True])
def test_s4_lifecycle_terminal_waits_queued_and_replays_acked_tail(
    s4_lifecycle,
    archive,
):
    from vllm.v1.unified_kv import replacement, warm_pins

    case = s4_lifecycle(archive=archive)
    session, connector = case.session, case.connector
    task = _s4_adapter_submit(case, metadata=case.metadata)
    rid = case.spec.request_ids[0]
    assert replacement.pending_writeback_request_ids() == frozenset({rid})
    connector._send_demand_terminal_notifications()
    connector.nixl_wrapper.send_notif.assert_not_called()
    connector._peer_fetch_negotiator.retire_request_owner.assert_not_called()
    assert connector._demand_terminal_pending == {rid}
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, task.ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native(task.ticket, phase="terminal", timeout_s=5)
    assert session.ledger.snapshot().metrics["pending"] == 0
    assert session.coordinator.has_pending
    assert replacement.pending_writeback_request_ids() == frozenset({rid})
    row = case.metadata.unified_kv_mirror_requests[rid].block_ids[0]
    assert row == case.rows[0]
    connector._send_demand_terminal_notifications()
    assert task.terminal_consumed and not session.coordinator.has_pending
    assert row == case.spec.table_cpu[2, :6].tolist()
    connector.nixl_wrapper.send_notif.assert_called_once_with(
        "agent-0",
        notif_msg=b"producer-request:1",
    )
    connector._peer_fetch_negotiator.retire_request_owner.assert_called_once_with(71)
    assert not connector._demand_terminal_pending
    assert not connector._demand_fetch_requests
    assert not warm_pins.warm_pin_keys(layer_name=LAYER_A, group_idx=0)
    connector._send_demand_terminal_notifications()
    assert connector.nixl_wrapper.send_notif.call_count == 1
    session.owner.poll_writeback_completions.assert_not_called()


@pytest.mark.parametrize("published", [False, True])
def test_s4_lifecycle_terminal_timeout_retains_native_owners(s4_lifecycle, published):
    from vllm.v1.unified_kv import replacement, warm_pins

    case = s4_lifecycle()
    session, connector = case.session, case.connector
    task = _s4_adapter_submit(case, metadata=case.metadata)
    if published:
        session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
        session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    rid = case.spec.request_ids[0]
    mirror = case.archives[rid]
    pins = warm_pins.warm_pin_keys(layer_name=LAYER_A, group_idx=0)
    connector._demand_terminal_deadlines[rid] = 0.0
    # An expired deadline neither retires the binding nor raises here: this
    # runs in get_finished, after this step's fault check consumed its input,
    # so a raise would abort this rank alone. The drain owns that report.
    for _ in range(2):
        connector._send_demand_terminal_notifications()
    assert connector._demand_terminal_drain_reported == {rid}
    assert connector._demand_terminal_pending == {rid}
    assert rid in connector._demand_fetch_requests
    assert connector._demand_terminal_deadlines == {rid: 0.0}
    assert rid in connector._pending_warm_releases
    assert replacement._ARCHIVE_SOURCE_MIRRORS[rid] is mirror
    assert warm_pins.warm_pin_keys(layer_name=LAYER_A, group_idx=0) == pins
    connector.nixl_wrapper.send_notif.assert_not_called()
    connector._peer_fetch_negotiator.retire_request_owner.assert_not_called()
    with pytest.raises(RuntimeError, match="cannot retire"):
        connector._retire_request_binding(rid)
    assert rid in connector._demand_fetch_requests
    if not published:
        session.adapter.cancel(task, torch.cuda.current_stream().cuda_stream)
        session.adapter.wait((task,), phase="terminal", timeout_s=5)
    else:
        _s4_adapter_finish(case, task)


@pytest.mark.parametrize("wait", [False, True])
def test_s4_lifecycle_archive_drain_includes_unreplayed_tail(s4_lifecycle, wait):
    from vllm.v1.unified_kv.staging_provider import drain_archive_remaps

    case = s4_lifecycle()
    session = case.session
    task = _s4_adapter_submit(case, metadata=case.metadata)
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    batch = _s2_result(session, task.ticket)
    _s2_ack(session, batch.descriptor_slot, batch.writeback_seq).synchronize()
    session.worker.wait_native(task.ticket, phase="terminal", timeout_s=5)
    assert session.coordinator.has_pending
    assert session.ledger.snapshot().metrics["pending"] == 0
    drain_archive_remaps(wait=wait)
    assert task.terminal_consumed and not session.coordinator.has_pending
    assert (
        case.metadata.unified_kv_mirror_requests[case.spec.request_ids[0]].block_ids[0]
        == case.spec.table_cpu[2, :6].tolist()
    )
    session.owner.poll_writeback_completions.assert_not_called()


def test_s4_lifecycle_warm_ack_replays_before_owner_update_and_unpin(
    s4_lifecycle,
    monkeypatch,
):
    from vllm.v1.unified_kv import warm_pins

    case = s4_lifecycle()
    session, connector = case.session, case.connector
    task = _s4_adapter_submit(case, metadata=case.metadata)
    session.adapter.arm(task, torch.cuda.current_stream().cuda_stream)
    session.worker.wait_native(task.ticket, phase="gpu_retired", timeout_s=5)
    rid = case.spec.request_ids[0]
    mirror = case.archives[rid]
    events = []
    swap, own = mirror.complete_swap, mirror.mark_decode_owned
    unpin = warm_pins.release_warm_pins

    def record_swap(*args, **kwargs):
        events.append("swap")
        swap(*args, **kwargs)

    def record_owner(*args, **kwargs):
        assert events == ["swap", "swap"]
        assert warm_pins.warm_pin_keys(layer_name=LAYER_A, group_idx=0)
        events.append("owner")
        own(*args, **kwargs)

    def record_unpin(request_id):
        assert events == ["swap", "swap", "owner"]
        events.append("unpin")
        unpin(request_id)

    monkeypatch.setattr(mirror, "complete_swap", record_swap)
    monkeypatch.setattr(mirror, "mark_decode_owned", record_owner)
    monkeypatch.setattr(warm_pins, "release_warm_pins", record_unpin)
    connector.on_unified_kv_warm_ack(
        prefill_request_id=71,
        producer_request_id="producer-request",
        request_generation=case.spec.request_generations[0],
        handoff_epoch=1,
    )
    assert events == ["swap", "swap", "owner", "unpin"]
    assert not warm_pins.warm_pin_keys(layer_name=LAYER_A, group_idx=0)
    assert not connector._pending_warm_releases
    assert mirror.valid
    _s4_adapter_finish(case, task)


def test_s4_adapter_refuses_legacy_ack_and_unproven_close(s4_adapter):
    session = s4_adapter()
    worker = session.adapter
    with pytest.raises(RuntimeError, match="ACKs belong"):
        worker.reap_completions(session.coordinator, ())
    worker.bind_session(session.owner, session.coordinator, session.lru, 0)
    session.owner._ext.view_bytes.assert_called_once()
    with pytest.raises(RuntimeError, match="verified remote stop"):
        worker.close(timeout_s=0)
    assert worker._sessions[id(session.owner)] is session.owner
    assert worker._coordinator is session.coordinator
    assert not worker._closed and not session.ledger.snapshot().closed
    # This fixture has never exported IPC and has no remote producer.
    worker.close(timeout_s=5, remote_stopped=True)
    assert worker._closed and not worker._sessions
