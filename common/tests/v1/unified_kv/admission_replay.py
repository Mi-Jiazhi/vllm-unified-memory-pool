# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Standalone submit/execute harness for the admission worker's host phases.

Purpose: the per-phase attribution of ``AdmissionWorker::process`` used to be
obtainable only from a full P/D benchmark (~6 minutes, two engines, four
ranks). Most of that machinery exists to produce *inputs*; the phases
themselves only need one task shape. This harness drives the real C++ worker
directly -- thread A (this one) submits, thread B (the worker's lane) executes
-- and loops until the trace windows print, which takes seconds.

WHAT THIS DOES NOT MEASURE
--------------------------
The ``d2h`` phase's ``sync`` sub-phase is a ``cudaEventSynchronize`` on the
main stream's ``inputs_ready`` edge, i.e. how far the GPU lags the submitting
thread. In production that lag is ~300us and is the single largest phase. Here
there is no model, so the GPU is idle and ``sync`` collapses to near zero.

Consequences, both of which have burned us before:

* Absolute ``total_p50`` from this harness is NOT comparable to the e2e number.
* A change that trades host cycles for earlier arrival at the sync point looks
  like a pure win here and is a net LOSS in production, because the saving is
  reabsorbed by a longer ``sync``. That exact trade has been measured twice
  (2026-08-27, 2026-08-31) and regressed both times.

So: use this to compare **host-side phases** (``plan``, ``rows``, ``enqueue``
and its sub-split, ``commit``, ``replay``) against each other and across code
versions. Confirm any resulting change with the e2e ``kind=layer`` drain
trimmed_mean before believing it.

KEEPING THE WORKLOAD NON-DEGENERATE
-----------------------------------
Replaying one fixed task in a loop measures almost nothing: the first iteration
admits every miss page and commits it as resident, so from the second on the
plan finds each "miss" already resident, emits no remaps, and the copy, the
block-table patch and the commit all become no-ops. Two modes avoid that:

* ``--mode rotate`` (default for synthetic tasks): the block-table row backs
  only a resident window and each iteration selects a different page set, so
  misses keep arriving and residency migrates -- the production shape, which
  also keeps ``sync_row``'s snapshot fast path in play. Miss volume per layer is
  set by the ``pages_per_request`` / ``topk_width`` ratio.
* ``--mode reset`` (default when replaying a recording): restore the pristine
  block table and clear the LRU before every iteration, so each one reproduces
  the captured task byte for byte. Best for A/B, but note it forces the
  ``sync_row`` full-rebuild path that production usually skips, which inflates
  the ``plan`` phase.

Usage
-----
Synthetic task (no recording needed)::

    UNIFIED_KV_ADMISSION_TRACE=1 .vllm/bin/python \\
        tests/v1/unified_kv/admission_replay.py --iters 400

Replay a task captured from a real run::

    # in the e2e run:
    UNIFIED_KV_ADMISSION_RECORD=/tmp/ukv_task ... bash pd_dsv4_run/...
    # then:
    UNIFIED_KV_ADMISSION_TRACE=1 .vllm/bin/python \\
        tests/v1/unified_kv/admission_replay.py --task /tmp/ukv_task.rank0.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module  # noqa: E402

# Defaults chosen to match the bs=32 / LongBench-12k shape the e2e numbers come
# from: 32 requests, 512-wide topk selection, ~750 logical pages per request.
DEFAULT_NUM_REQUESTS = 32
DEFAULT_TOPK_WIDTH = 512
DEFAULT_PAGES_PER_REQUEST = 750
DEFAULT_TOKENS_PER_PAGE = 64
# Page payload geometry. The C++ submit() validates the last dim is exactly
# 584 (the model's per-token storage width) and that staging and persistent
# pages agree on every dim but the first, so the page shape is
# [storage_block_size, 584]. With storage_block_size=8 and bf16 that is the
# real 9344 B/page footprint the e2e numbers come from.
PAYLOAD_WIDTH = 584
DEFAULT_STORAGE_BLOCK_SIZE = 8
# Held-over fraction of the page selection between steps. Tuned so the mean
# remap count per layer lands in the same ballpark as production; a uniform
# redraw (reuse_frac=0) misses on nearly everything and inflates `plan` ~30x.
DEFAULT_REUSE_FRAC = 0.98


def _synthetic_task(
    *,
    device: torch.device,
    num_requests: int,
    topk_width: int,
    pages_per_request: int,
    tokens_per_page: int,
    storage_block_size: int,
    reuse_frac: float,
) -> dict:
    """Build one layer's worth of inputs with the production shapes.

    Residency is deliberately partial: the block-table row backs only the first
    ``topk_width`` logical pages, so a selection drawn from the full
    ``pages_per_request`` range misses on everything outside that window and the
    plan has to evict. That is the branch the e2e phase numbers come from -- a
    fully backed row would make every page a hit and time nothing.
    """
    generator = torch.Generator().manual_seed(1234)
    num_tokens = num_requests  # decode: one token per request

    page_ids = torch.zeros((num_tokens, topk_width), dtype=torch.int32)
    remote_pages = torch.full((num_tokens, topk_width), -1, dtype=torch.int32)

    table_width = pages_per_request
    # Only a prefix window is backed; -1 means "not resident", which is what
    # makes the rest of the row's pages misses.
    block_table_cpu = torch.full(
        (num_requests, table_width), -1, dtype=torch.int32
    )
    resident = min(topk_width, table_width)
    block_table_cpu[:, :resident] = (
        torch.arange(num_requests * resident, dtype=torch.int32).reshape(
            num_requests, resident
        )
        + 1
    )
    block_table_row_lens = torch.full(
        (num_requests,), table_width, dtype=torch.int32
    )

    token_to_req = torch.arange(num_tokens, dtype=torch.int32)
    is_valid = torch.ones(num_tokens, dtype=torch.bool)

    # Staging arena must hold the whole compact miss list: worst case every
    # selected page is a miss.
    staging_slots = num_requests * topk_width
    # Persistent cache must cover every block id the plan can name; the plan
    # reuses victims' blocks, so the resident window's ids bound it.
    persistent_slots = num_requests * resident + 1
    page_shape = (storage_block_size, PAYLOAD_WIDTH)
    staging_cache = torch.zeros(
        (staging_slots, *page_shape), dtype=torch.bfloat16, device=device
    )
    persistent_cache = torch.zeros(
        (persistent_slots, *page_shape), dtype=torch.bfloat16, device=device
    )

    task = {
        "page_ids": page_ids.to(device),
        "remote_pages": remote_pages.to(device),
        "token_to_req": token_to_req.to(device),
        "is_valid": is_valid.to(device),
        "staging_cache": staging_cache,
        "persistent_cache": persistent_cache,
        "layer_name": "model.layers.0.self_attn",
        "group_idx": 0,
        "request_ids": [f"req-{i}" for i in range(num_requests)],
        "request_generations": [0] * num_requests,
        "prompt_lens": [pages_per_request * tokens_per_page] * num_requests,
        "access_steps": list(range(num_requests)),
        "tokens_per_page": tokens_per_page,
        "num_requests": num_requests,
        "block_table_cpu": block_table_cpu,
        "block_table_gpu": block_table_cpu.to(device),
        "block_table_row_lens": block_table_row_lens,
        "row_index_map": {f"req-{i}": i for i in range(num_requests)},
    }
    # The rotation keeps drawing fresh selections from here.
    task["_generator"] = generator
    task["_pages_per_request"] = pages_per_request
    task["_topk_width"] = topk_width
    task["_reuse_frac"] = reuse_frac
    return task


def _rotate_selection(task: dict) -> None:
    """Draw a fresh page selection, so misses keep arriving across iterations.

    Selections carry temporal locality: ``reuse_frac`` of each request's pages
    are held over from the previous step and the rest are redrawn. Without this
    (i.e. a uniform random draw every iteration) nearly every selected page is
    non-resident and the plan evicts on almost all of them, which inflates the
    ``plan`` phase by more than an order of magnitude over the real workload.
    Locality is the property that makes production's miss volume small.

    Every selected page is also listed as a miss candidate; the C++ plan is
    what decides which of them are actually non-resident, exactly as in
    production (``remote_pages`` is the detection kernel's *candidate* output,
    not a pre-filtered list).
    """
    generator = task["_generator"]
    pages_per_request = task["_pages_per_request"]
    topk_width = task["_topk_width"]
    reuse_frac = task["_reuse_frac"]
    num_tokens = task["num_requests"]
    previous = task.get("_previous_selection")

    keep = int(topk_width * reuse_frac)
    selection = torch.empty((num_tokens, topk_width), dtype=torch.int32)
    for token in range(num_tokens):
        fresh = torch.randperm(pages_per_request, generator=generator)[
            :topk_width
        ].to(torch.int32)
        if previous is None or keep <= 0:
            selection[token] = fresh
            continue
        # Hold over a prefix of last step's pages, fill the rest with pages
        # not already held (duplicates would just be deduped by the grouping
        # and would silently shrink the effective selection width).
        held = previous[token, :keep]
        held_set = set(held.tolist())
        extra = [p for p in fresh.tolist() if p not in held_set]
        needed = topk_width - keep
        if len(extra) < needed:
            pool = [
                p for p in range(pages_per_request) if p not in held_set
            ]
            extra = pool[:needed]
        selection[token] = torch.cat(
            [held, torch.tensor(extra[:needed], dtype=torch.int32)]
        )
    task["_previous_selection"] = selection
    task["page_ids"].copy_(selection.to(task["page_ids"].device))
    task["remote_pages"].copy_(selection.to(task["remote_pages"].device))


def _task_from_recording(path: Path, device: torch.device) -> dict:
    """Rebuild a submit() input set from a UNIFIED_KV_ADMISSION_RECORD dump.

    The two caches are recreated from their recorded shapes rather than
    restored: the persistent cache is gigabytes and its contents do not affect
    any timed phase.
    """
    payload = torch.load(path, weights_only=False)
    device_keys = (
        "page_ids",
        "remote_pages",
        "token_to_req",
        "is_valid",
        "block_table_gpu",
    )
    task = {}
    for key, value in payload.items():
        if key in ("tag", "staging_cache_shape", "staging_cache_dtype",
                   "persistent_cache_shape", "persistent_cache_dtype",
                   "staging_partition", "prepared"):
            continue
        if isinstance(value, torch.Tensor) and key in device_keys:
            task[key] = value.to(device)
        else:
            task[key] = value

    staging_shape = payload["staging_cache_shape"]
    persistent_shape = payload["persistent_cache_shape"]
    task["staging_cache"] = torch.zeros(
        staging_shape, dtype=payload["staging_cache_dtype"], device=device
    )
    task["persistent_cache"] = torch.zeros(
        persistent_shape,
        dtype=payload["persistent_cache_dtype"],
        device=device,
    )
    task.pop("staging_slot_base", None)
    print(
        f"loaded task from {path}: num_requests={task.get('num_requests')} "
        f"page_ids={tuple(task['page_ids'].shape)} "
        f"staging={tuple(staging_shape)} persistent={tuple(persistent_shape)}"
    )
    return task


def run(task: dict, iters: int, warmup: int, mode: str) -> tuple[float, list[int]]:
    """Submit `iters` tasks and wait each out.

    Returns ``(wall_seconds, remaps_per_measured_iteration)``. The remap census
    is what tells you whether the workload was real: a loop that plans nothing
    still reports plausible-looking phases.

    One task in flight at a time, which matches the single-lane production
    shape (a partition with a pending task is rejected upstream, so a lane
    never holds two). The main thread's role here is exactly the production
    one: submit, then wait for the result.
    """
    cpp = cpp_worker_lru_module()
    if cpp is None:
        raise SystemExit("unified_kv_lru extension not built")
    lru = cpp.WorkerLru(10)
    # Pass the device-grouping launcher address, or the worker silently falls
    # back to the host bitmap and any Tier 2 A/B measures nothing.
    from vllm.v1.unified_kv.worker_placement import (
        _group_pages_launcher_address,
    )

    group_addr = _group_pages_launcher_address()
    if group_addr == 0:
        print(
            "NOTE: peer-fetch device grouping unavailable; the worker will use "
            "the host bitmap path.",
            file=sys.stderr,
        )
    worker = cpp.AdmissionWorker(lru, 0, group_addr)

    # Private bookkeeping keys the C++ submit() must not see.
    submit_kwargs = {k: v for k, v in task.items() if not k.startswith("_")}
    pristine_cpu = task["block_table_cpu"].clone()
    pristine_gpu = task["block_table_gpu"].clone()

    total = warmup + iters
    remap_counts: list[int] = []
    start = None
    for i in range(total):
        if mode == "rotate":
            _rotate_selection(task)
        elif mode == "reset":
            # Restore the captured pre-state so every iteration replays the
            # same task: the worker patched both tables in place last round,
            # and the LRU now believes those pages are resident.
            task["block_table_cpu"].copy_(pristine_cpu)
            task["block_table_gpu"].copy_(pristine_gpu)
            lru.clear()
        if i == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        tag = i + 1
        # Mark the inputs-ready edge the way the model runner does, so the
        # worker's first stream wait has a real event to bind to.
        worker.mark_inputs_ready(submit_kwargs["layer_name"])
        worker.submit(tag, **submit_kwargs)
        # No mirror dict and no fetch identity, so the worker falls back to the
        # consumed-event edge: publish it immediately, since there is no
        # attention here to order against.
        event = torch.cuda.Event()
        event.record()
        worker.signal_consumed(tag, event.cuda_event)
        remaps = worker.wait_result(tag)
        if i >= warmup:
            remap_counts.append(len(remaps))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    # A degenerate loop (every page already resident) reports fast, empty
    # phases and is the main way this harness can silently lie.
    mean_remaps = sum(remap_counts) / max(1, len(remap_counts))
    zero_iters = sum(1 for c in remap_counts if c == 0)
    print(
        f"remaps/iter: mean={mean_remaps:.1f} min={min(remap_counts)} "
        f"max={max(remap_counts)} zero_remap_iters={zero_iters}/{len(remap_counts)}"
    )
    if mean_remaps < 1.0:
        print(
            "WARNING: almost no remaps were planned, so the enqueue/patch/"
            "commit phases timed nothing. The workload is degenerate.",
            file=sys.stderr,
        )
    return elapsed, remap_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", type=Path, default=None,
        help="path to a UNIFIED_KV_ADMISSION_RECORD dump; synthetic if unset",
    )
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--mode", choices=("rotate", "reset"), default=None,
        help="rotate: fresh selection per iteration (default for synthetic). "
             "reset: restore pre-state and replay the same task (default for "
             "--task).",
    )
    parser.add_argument("--num-requests", type=int,
                        default=DEFAULT_NUM_REQUESTS)
    parser.add_argument("--topk-width", type=int, default=DEFAULT_TOPK_WIDTH)
    parser.add_argument("--pages-per-request", type=int,
                        default=DEFAULT_PAGES_PER_REQUEST)
    parser.add_argument("--tokens-per-page", type=int,
                        default=DEFAULT_TOKENS_PER_PAGE)
    parser.add_argument("--storage-block-size", type=int,
                        default=DEFAULT_STORAGE_BLOCK_SIZE)
    parser.add_argument(
        "--reuse-frac", type=float, default=DEFAULT_REUSE_FRAC,
        help="fraction of each step's page selection held over from the "
             "previous step; lower means more misses and a heavier plan",
    )
    parser.add_argument(
        "--no-trace", action="store_true",
        help="do not enable UNIFIED_KV_ADMISSION_TRACE (phase lines off)",
    )
    parser.add_argument(
        "--no-pinned-reuse", action="store_true",
        help="control arm: allocate the grouping's pinned buffers per call "
             "(sets UNIFIED_KV_ADMISSION_PINNED_REUSE=0)",
    )
    args = parser.parse_args()

    if args.no_pinned_reuse:
        os.environ["UNIFIED_KV_ADMISSION_PINNED_REUSE"] = "0"


    if not torch.cuda.is_available():
        raise SystemExit("this harness needs a GPU (the worker owns a stream)")
    device = torch.device("cuda:0")

    # The C++ side caches this in a function-local static on first use, which
    # happens no earlier than the first submit, so setting it here still takes
    # effect and saves the caller an env prefix.
    if not args.no_trace:
        os.environ.setdefault("UNIFIED_KV_ADMISSION_TRACE", "1")
    if os.environ.get("UNIFIED_KV_ADMISSION_TRACE") != "1":
        print(
            "NOTE: phase lines are off (--no-trace); only wall time is "
            "reported.",
            file=sys.stderr,
        )

    if args.task is not None:
        task = _task_from_recording(args.task, device)
        mode = args.mode or "reset"
    else:
        task = _synthetic_task(
            device=device,
            num_requests=args.num_requests,
            topk_width=args.topk_width,
            pages_per_request=args.pages_per_request,
            tokens_per_page=args.tokens_per_page,
            storage_block_size=args.storage_block_size,
            reuse_frac=args.reuse_frac,
        )
        mode = args.mode or "rotate"
    if mode == "rotate" and "_generator" not in task:
        raise SystemExit(
            "--mode rotate needs a synthetic task (a recording has no "
            "generator to draw fresh selections from); use --mode reset"
        )

    print(f"mode={mode} iters={args.iters} warmup={args.warmup}")
    elapsed, _ = run(task, args.iters, args.warmup, mode)
    per_task_ms = elapsed / args.iters * 1e3
    print(
        f"\n{args.iters} tasks in {elapsed:.3f}s "
        f"= {per_task_ms:.3f} ms/task (submit->wait_result round trip)"
    )
    print(
        "reminder: the `sync` sub-phase is ~0 here because no model is "
        "running; host phases only. See module docstring."
    )


if __name__ == "__main__":
    main()
