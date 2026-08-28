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
            )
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
    pipeline.drain()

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
    pipeline.drain()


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
    pipeline.drain()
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
    # The worker replayed the same patch into the Python block-id mirror.
    assert mirror_requests["req-a"].block_ids[0] == [-1, 10, 13, 12, -1, 14]
    assert mirror_requests["req-b"].block_ids[0] == [20, -1, 21, 23]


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
        _admission_pin_core,
        _parse_cpulist,
        _read_cpulist,
    )

    assert _parse_cpulist("0-3,8,10-12\n") == {0, 1, 2, 3, 8, 10, 11, 12}

    from vllm.v1.unified_kv.worker_placement import _current_cpu

    main_cpu = _current_cpu()
    allowed = os.sched_getaffinity(0)
    core = _admission_pin_core()
    if core is None:
        # Only legitimate on a single-cpu allowance or non-Linux.
        assert len(allowed) < 2 or not sys.platform.startswith("linux")
        return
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
    assert _admission_pin_core() == core
