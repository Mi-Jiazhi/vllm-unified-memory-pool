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
import random

import pytest
import os
import sys
import time

from pathlib import Path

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
    }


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
    torch.cuda.synchronize()
    assert torch.equal(persistent[10], staging[0])
    assert torch.equal(persistent[13], staging[1])
    assert torch.equal(persistent[21], staging[2])
    state_a = lru.debug_state("req-a", 0, "layer.0", 0)
    assert dict(state_a["logical_to_block"]) == {1: 10, 2: 13, 3: 12, 5: 14}

    # drain with nothing pending is a no-op
    pipeline.drain(full=True)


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

    torch.cuda.synchronize()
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
@pytest.mark.parametrize("device_grouping", [False, True])
@pytest.mark.parametrize(
    "dtype,valid_dtype",
    [(torch.int32, torch.bool), (torch.int64, torch.bool), (torch.int32, torch.int32)],
)
def test_native_plan_matches_sync_and_reuses_inputs(
    device_grouping, dtype, valid_dtype
):
    group_addr = 0
    if device_grouping:
        ext = _peer_fetch_ext()
        if ext is None:
            pytest.skip("device grouping extension unavailable")
        group_addr = ext.group_pages_waiter_address()
        assert group_addr
    torch.accelerator.set_device_index(0)
    lru = CPP.WorkerLru(protected_sink_pages=0)
    oracle = CPP.WorkerLru(protected_sink_pages=0)
    worker = CPP.AdmissionWorker(lru, 0, group_addr)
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
    pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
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
    pipeline = AdmissionPipeline(CPP.WorkerLru(protected_sink_pages=0))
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
        f"/sys/devices/system/cpu/cpu{main_cpu}/topology/"
        "thread_siblings_list"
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
        torch.cuda.synchronize()
        self._words.zero_()
        torch.cuda.synchronize()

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
    torch.cuda.synchronize()

    assert control.fault_code() == 0, "the spin timed out instead of landing"
    assert torch.equal(persistent[10], staging[0])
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

