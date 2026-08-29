# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Batched control-plane driver for worker-owned Unified KV page placement.

The admission decision lives on the host while its inputs live on the GPU, so
the naive per-request shape of this path pays one host synchronization per
request per layer and rescans shared tables per remap. This module restructures
the flow without changing its semantics:

* page selections are moved to the host with a constant number of transfers
  per layer and grouped by request on the CPU (the GPU packs ``(request,
  page)`` pairs into sortable keys so Python only walks distinct pages);
* on the compact peer-fetch layout the staged page list is the CSR-dense
  concatenation of each request's sorted distinct miss pages and compact
  position ``i`` occupies arena slot ``i``, so a remap resolves to a slot by
  prefix sum plus binary search on data already on the host, and the whole
  layer's copies batch into one indexed pass;
* off the compact layout, staged-page identity lookup uses one prebuilt map
  instead of a linear scan per remap;
* block-table patches for one request are merged into a single call, with a
  per-remap fallback when the batch patch callable is not wired.
"""

from __future__ import annotations

import functools
import os
import time
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from vllm.v1.unified_kv.worker_lru import (
    WorkerKVLRU,
    WorkerLRURemap,
    cpp_worker_lru_module,
)

# Request/page packing stride for the GPU-side unique: logical page ids are
# int32, so 2**32 keys per request keep the packed key injective in int64.
_REQ_KEY_STRIDE = 1 << 32

_DRAIN_TIMING = os.environ.get("UNIFIED_KV_ADMISSION_DRAIN_TIMING") == "1"
_drain_stats = {"count": 0, "wait_ns": 0, "total_ns": 0, "max_ns": 0}
_DRAIN_LOG_EVERY = 500


def _record_drain_timing(wait_ns: int, total_ns: int) -> None:
    s = _drain_stats
    s["count"] += 1
    s["wait_ns"] += wait_ns
    s["total_ns"] += total_ns
    s["max_ns"] = max(s["max_ns"], total_ns)
    if s["count"] % _DRAIN_LOG_EVERY == 0:
        n = s["count"]
        print(
            f"ukv-admission drain timing: n={n} "
            f"avg_wait={s['wait_ns'] / n / 1e3:.1f}us "
            f"avg_total={s['total_ns'] / n / 1e3:.1f}us "
            f"max_total={s['max_ns'] / 1e3:.1f}us",
            flush=True,
        )


class AdmissionPipeline:
    """Per-worker coordinator that runs admission on the C++ worker thread.

    One layer's admission (page grouping, LRU plan, staged copies, commit)
    overlaps the same layer's attention on the GPU and the next layer's host
    work. The single synchronization point is :meth:`drain`, invoked before
    the next fetch claims the same staging partition and once at the end of
    the step for the trailing layers.

    With a multi-buffered workspace, events rotate through N staging
    partitions and each partition has its own pending slot: the drain before
    layer i's fetch only waits for layer i-N's admission (the previous user
    of that partition), giving the copies N-1 extra layers of cover.
    """

    def __init__(self, worker_lru) -> None:
        module = cpp_worker_lru_module()
        if module is None or not hasattr(module, "AdmissionWorker"):
            raise RuntimeError("AdmissionWorker extension is not available")
        self.worker_lru = worker_lru
        self._worker = module.AdmissionWorker(worker_lru)
        self._tag = 0
        self._pending: dict[int, tuple] = {}
        self._last_submit_partition = 0
        # One-off consumed events (non-ring fallback) must stay alive until
        # the drain: the C++ worker stores the raw handle, and a Python-side
        # GC of the event would leave the worker waiting on a destroyed
        # cudaEvent_t.
        self._one_off_consumed_events: list[torch.cuda.Event] = []

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    def submit(
        self,
        *,
        prepared,
        provider,
        worker_patch=None,
        worker_patch_batch=None,
        page_ids: torch.Tensor,
        remote_pages: torch.Tensor,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        persistent_kv_cache: torch.Tensor,
        layer_name: str,
        group_idx: int,
        num_requests: int,
        request_ids: Sequence[str | None],
        request_generations: Sequence[int] | None,
        prompt_lens: Sequence[int] | None,
        access_steps: Sequence[int],
        block_table_cpu: torch.Tensor,
        block_table_gpu: torch.Tensor,
        block_table_row_lens: torch.Tensor,
        row_index_map: dict,
        tokens_per_page: int,
        staging_slot_base: int = 0,
        staging_partition: int = 0,
        mirror_requests: dict | None = None,
    ) -> None:
        """Hand one layer's admission to the worker thread.

        Must be called before the staging-consuming attention kernels are
        queued; call :meth:`signal_consumed` once they are.
        ``staging_slot_base`` shifts the compact copy slots into this event's
        arena partition; ``staging_partition`` selects the pending slot.

        The C++ worker owns the whole chain: it resolves each request's batch
        row from ``row_index_map`` (req_id -> row, C-API dict lookups under
        the submit GIL), reads block rows straight from ``block_table_cpu``
        (bounded by ``block_table_row_lens``), plans, copies, patches the
        persistent tables, commits, and — when ``mirror_requests`` (the
        runner's request dict) is given — replays the patch into the Python
        block-id mirror itself, all GIL-free except that brief replay.
        ``drain`` then just waits and releases the arena.
        """
        partition = int(staging_partition)
        if partition < 0:
            raise ValueError(f"invalid staging partition {partition}")
        if partition in self._pending:
            raise RuntimeError("admission pipeline already has a pending layer")
        self._tag += 1
        mirror_mode = mirror_requests is not None
        # Drain offload: in mirror mode the worker thread owns the whole
        # chain including the Python mirror replay, so it can also do the
        # partition-release bookkeeping at the exact moment it knows the
        # copies are complete. The main thread's drain then degenerates to a
        # flag read (and a rare wait when the worker genuinely lags). The
        # non-mirror path keeps the remaps consumer on the drain, so no
        # callback is registered there.
        on_complete = None
        if mirror_mode:
            on_complete = functools.partial(
                self._on_admission_complete, partition, prepared, provider
            )
        self._worker.submit(
            self._tag,
            page_ids,
            remote_pages,
            token_to_req,
            is_valid,
            prepared.staging_cache,
            persistent_kv_cache,
            layer_name,
            group_idx,
            list(request_ids),
            (
                [int(g) for g in request_generations]
                if request_generations is not None
                else None
            ),
            [int(p) for p in prompt_lens] if prompt_lens is not None else None,
            [int(s) for s in access_steps],
            tokens_per_page,
            num_requests,
            staging_slot_base,
            block_table_cpu,
            block_table_gpu,
            block_table_row_lens,
            row_index_map,
            mirror_requests,
            on_complete,
        )
        self._pending[partition] = (
            self._tag,
            prepared,
            provider,
            mirror_mode,
            worker_patch,
            worker_patch_batch,
        )
        self._last_submit_partition = partition

    def _on_admission_complete(self, partition, prepared, provider) -> None:
        """Worker-thread completion hook: release the arena partition.

        Runs on the admission worker (under the GIL) after its copies are
        known complete — the only thread that can know that without a wait.
        Popping the pending slot is what turns the main thread's drain into
        a no-op.
        """
        try:
            provider.release_after_host_sync(prepared)
        finally:
            self._pending.pop(partition, None)

    def signal_consumed(self, prepared) -> None:
        """Report that this layer's staging-consuming kernels are queued.

        The caller hands over the prepared fetch instead of relying on the
        last-submitted partition: the consumed edge is a property of the
        published fetch (the Phase-B publish thread will order on the same
        event), not of this pipeline's submission state machine. The ring
        event is recorded here, on the calling (main) stream, right after
        the consuming kernels were queued.
        """
        event = getattr(prepared, "consumed_event", None)
        if event is None:
            # Non-ring fallback (unit-test doubles, third-party prepared
            # fetches): a one-off event still gives the worker its edge.
            event = torch.cuda.Event()
            self._one_off_consumed_events.append(event)
        event.record()
        pending = self._pending.get(int(getattr(prepared, "staging_partition", 0)))
        if pending is not None:
            self._worker.signal_consumed(pending[0], event.cuda_event)

    def drain(self, partition: int = 0) -> None:
        """Finish the partition's pending layer: patch, release the arena half.

        Mirror-mode layers self-release on the worker thread (the completion
        callback registered at submit), so a pending slot is present here
        only while the worker genuinely lags — the wait is then real
        backpressure, not bookkeeping. The non-mirror path still consumes
        the remaps and releases here.
        """
        pending = self._pending.pop(partition, None)
        if pending is None:
            return
        (
            tag,
            prepared,
            provider,
            mirror_mode,
            worker_patch,
            worker_patch_batch,
        ) = pending
        t0 = time.perf_counter_ns() if _DRAIN_TIMING else 0
        if mirror_mode:
            # The worker already patched the persistent tables and replayed
            # the Python mirror; the partition release is done by its
            # completion callback. A still-pending slot means the worker is
            # behind: wait (propagating any worker error); the callback ran
            # before done_ was published, so the release is already done.
            self._worker.wait_result_discard(tag)
            t1 = time.perf_counter_ns() if _DRAIN_TIMING else 0
        else:
            remaps = self._worker.wait_result(tag)
            t1 = time.perf_counter_ns() if _DRAIN_TIMING else 0
            if remaps:
                if _REMAP_TRACE:
                    _record_remap_count(len(remaps))
                if worker_patch_batch is not None:
                    worker_patch_batch(remaps)
                else:
                    for remap in remaps:
                        worker_patch(remap)
            provider.release_after_host_sync(prepared)
        # The worker has consumed every queued edge for this partition;
        # one-off fallback events may now be collected.
        self._one_off_consumed_events.clear()
        if _DRAIN_TIMING:
            _record_drain_timing(t1 - t0, time.perf_counter_ns() - t0)

    def discard(self) -> None:
        """Fault path: let the worker finish, but skip patch and release.

        The caller is aborting the prepared fetch (which releases the arena);
        the wait here only keeps the worker's copies from racing a later
        fetch that reuses the arena.
        """
        pending = self._pending.pop(self._last_submit_partition, None)
        if pending is None:
            return
        tag = pending[0]
        event = getattr(pending[1], "consumed_event", None)
        if event is None:
            # The worker blocks on the consumed edge; a one-off event keeps
            # the abort path from deadlocking when the prepared fetch did
            # not carry a ring slot.
            event = torch.cuda.Event()
            self._one_off_consumed_events.append(event)
        event.record()
        self._worker.signal_consumed(tag, event.cuda_event)
        self._worker.wait_result(tag)
        self._one_off_consumed_events.clear()


_ADMISSION_PIPELINE: AdmissionPipeline | None = None
_ADMISSION_PIPELINE_LRU = None

# Debug-only remap census (UNIFIED_KV_REMAP_TRACE=1): remaps per drain.
_REMAP_TRACE = os.environ.get("UNIFIED_KV_REMAP_TRACE") == "1"
_remap_stats = {"drains": 0, "remaps": 0, "max": 0}
_REMAP_LOG_EVERY = 100


def _record_remap_count(count: int) -> None:
    s = _remap_stats
    s["drains"] += 1
    s["remaps"] += count
    s["max"] = max(s["max"], count)
    if s["drains"] % _REMAP_LOG_EVERY == 0:
        n = s["drains"]
        print(
            f"ukv-admission remaps: n={n} mean={s['remaps'] / n:.1f} "
            f"max={s['max']}",
            flush=True,
        )


def _parse_cpulist(text: str) -> set[int]:
    """Parse a sysfs cpulist ("0-3,8,10-12") into a cpu set."""
    cores: set[int] = set()
    for part in text.strip().split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cores.update(range(int(lo), int(hi) + 1))
        elif part:
            cores.add(int(part))
    return cores


def _read_cpulist(path) -> set[int] | None:
    try:
        with open(path) as fh:
            return _parse_cpulist(fh.read())
    except OSError:
        return None


def _current_cpu() -> int | None:
    """The calling thread's most recent CPU, or None when unknowable."""
    getcpu = getattr(os, "sched_getcpu", None)
    if getcpu is not None:
        try:
            return getcpu()
        except OSError:
            return None
    try:
        with open("/proc/self/stat") as fh:
            # Field 39 (1-indexed) is the processor; the comm field can
            # contain spaces, so split after the closing paren.
            fields = fh.read().rsplit(") ", 1)[1].split()
            return int(fields[36])
    except (OSError, ValueError, IndexError):
        return None


def _admission_pin_core() -> int | None:
    """Pick a CPU for the admission worker thread, topology-aware.

    Constraints, in order: inside the process's allowed set; on the same
    NUMA node as the calling (main) thread — the worker's hot data (the
    CPU block table) is main-thread-allocated and node-local; on a
    different physical core than the main thread — SMT siblings share a
    core's execution units, so pinning next to a sibling would not
    de-conflict anything; and distinct across sibling worker processes.

    The cross-process choice indexes the sorted target list by the TP rank:
    every worker on a NUMA node derives the same list, so rank-based
    indexing picks distinct cores by construction. (The previous pid-hash
    pick had no coordination: when two ranks' hashes collided, their
    admission threads time-shared one core, the straggling ranks gated
    every allreduce, and decode ran ~2.3x slower for the whole run.)
    """
    import sys

    if not sys.platform.startswith("linux"):
        return None
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None
    main_cpu = _current_cpu()
    if main_cpu is None or len(allowed) < 2:
        return None
    main_siblings = _read_cpulist(
        f"/sys/devices/system/cpu/cpu{main_cpu}/topology/"
        "thread_siblings_list"
    )
    if main_siblings is None:
        main_siblings = {main_cpu}

    # Restrict to the main thread's NUMA node when that leaves a choice.
    node_cpus: set[int] | None = None
    for node_dir in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        cores = _read_cpulist(node_dir / "cpulist")
        if cores and main_cpu in cores:
            node_cpus = cores
            break
    candidates = set(allowed)
    if node_cpus is not None and (candidates & node_cpus) - main_siblings:
        candidates &= node_cpus
    if not candidates:
        return None

    # One target per physical core: two workers never land on sibling
    # threads. The main thread's own core group stays in the list so that
    # every same-node worker derives the SAME sorted list — rank indexing is
    # then collision-free across processes.
    by_physical_core: dict[frozenset, int] = {}
    for cpu in sorted(candidates):
        siblings = _read_cpulist(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/"
            "thread_siblings_list"
        )
        key = frozenset(siblings) if siblings else frozenset({cpu})
        by_physical_core.setdefault(key, cpu)
    targets = sorted(by_physical_core.values())
    main_core = frozenset(main_siblings)

    def _physical_core_of(cpu: int) -> frozenset:
        siblings = _read_cpulist(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/"
            "thread_siblings_list"
        )
        return frozenset(siblings) if siblings else frozenset({cpu})

    rank = None
    world_size = 4
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            rank = get_tensor_model_parallel_rank()
            try:
                world_size = max(1, get_tensor_model_parallel_world_size())
            except Exception:
                world_size = 4
    except Exception:
        rank = None

    if rank is not None:
        # Ranks occupy indices {rank, rank+world_size, ...} modulo the list:
        # stepping by world_size keeps a displaced rank clear of every other
        # rank's base index, so picks stay pairwise distinct even when a
        # rank's own main core forces it off its base slot.
        index = rank % len(targets)
        pick = targets[index]
        steps = 0
        while (
            _physical_core_of(pick) == main_core
            and steps * world_size < len(targets)
        ):
            index = (index + world_size) % len(targets)
            pick = targets[index]
            steps += 1
        return pick
    # Fallback for un-parallel contexts (tests, tools): keep the old
    # per-process hash but exclude the main core group outright.
    targets = [cpu for cpu in targets if _physical_core_of(cpu) != main_core]
    if not targets:
        return None
    return targets[os.getpid() % len(targets)]


def _configure_admission_pin() -> None:
    """Export the topology-aware pin target for the C++ worker thread.

    An explicitly set UNIFIED_KV_ADMISSION_CORE (core number, or "off")
    always wins; otherwise the computed core is exported and the C++
    thread applies it at startup.
    """
    if os.environ.get("UNIFIED_KV_ADMISSION_CORE"):
        return
    core = _admission_pin_core()
    if core is None:
        return
    os.environ["UNIFIED_KV_ADMISSION_CORE"] = str(core)
    print(
        f"ukv-admission pin target: cpu {core} (pid {os.getpid()}, "
        "same NUMA node as the main thread, distinct physical core; "
        "set UNIFIED_KV_ADMISSION_CORE to override)",
        flush=True,
    )


def get_admission_pipeline(worker_lru) -> AdmissionPipeline | None:
    """Return the per-process async admission pipeline, or None when disabled.

    Requires the C++ extension (``AdmissionWorker``) and the async layout;
    set ``UNIFIED_KV_ADMISSION_ASYNC=0`` to force the synchronous driver.
    """
    global _ADMISSION_PIPELINE, _ADMISSION_PIPELINE_LRU
    if os.environ.get("UNIFIED_KV_ADMISSION_ASYNC", "1") == "0":
        return None
    module = cpp_worker_lru_module()
    if module is None or not hasattr(module, "AdmissionWorker"):
        return None
    if _ADMISSION_PIPELINE is None:
        _configure_admission_pin()
        _ADMISSION_PIPELINE = AdmissionPipeline(worker_lru)
        _ADMISSION_PIPELINE_LRU = worker_lru
    elif _ADMISSION_PIPELINE_LRU is not worker_lru:
        raise RuntimeError("admission pipeline is bound to a different LRU")
    return _ADMISSION_PIPELINE


def drain_admission_pipeline() -> None:
    """End-of-step hook: finish any trailing layers' deferred admissions."""
    if _ADMISSION_PIPELINE is not None:
        for partition in list(_ADMISSION_PIPELINE._pending):
            _ADMISSION_PIPELINE.drain(partition)
    # Deferred block-table patches must land before the step returns: the
    # scheduler can then finish requests and condense the batch, which
    # reassigns block-table rows that a late patch would otherwise write.
    from vllm.v1.unified_kv.patch_worker import flush_patches

    flush_patches()


def _unique_pages_by_request(
    pages: torch.Tensor,
    token_to_req: torch.Tensor,
    keep_token: torch.Tensor,
    num_requests: int,
) -> list[list[int]]:
    """Group distinct non-negative page ids by owning request.

    Args:
        pages: ``[num_tokens, width]`` page ids; negative entries are
            sentinels and dropped.
        token_to_req: ``[num_tokens]`` request index per token.
        keep_token: ``[num_tokens]`` validity mask; padding tokens are
            excluded so stale selections never enter the LRU.
        num_requests: Number of decode requests; out-of-range request
            indices are dropped defensively.

    Returns:
        ``num_requests`` sorted lists of distinct page ids.
    """
    num_tokens, width = pages.shape
    req = token_to_req.to(torch.int64).unsqueeze(1).expand(num_tokens, width)
    page = pages.to(torch.int64)
    mask = keep_token.unsqueeze(1) & (page >= 0) & (req >= 0) & (req < num_requests)
    # ``unique`` sorts by key, i.e. by (request, page), so one host transfer
    # plus C-speed span slicing replaces a per-element Python grouping loop.
    keys = torch.unique((req * _REQ_KEY_STRIDE + page)[mask]).cpu()
    if keys.numel() == 0:
        return [[] for _ in range(num_requests)]
    key_reqs = torch.div(keys, _REQ_KEY_STRIDE, rounding_mode="floor")
    flat_pages = (keys - key_reqs * _REQ_KEY_STRIDE).tolist()
    counts = torch.bincount(key_reqs, minlength=num_requests).tolist()
    grouped: list[list[int]] = []
    offset = 0
    for count in counts:
        grouped.append(flat_pages[offset : offset + count])
        offset += count
    return grouped


def group_pages_by_request(
    *,
    page_ids: torch.Tensor,
    remote_pages: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    num_requests: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Aggregate selected and miss pages per request with one device pass.

    Replaces the per-request GPU masked gather plus ``tolist`` (one host
    synchronization each) with a constant number of transfers per layer.
    When the C++ extension is loaded the raw page tensors are copied into
    one pinned staging buffer behind a single stream synchronization and
    the dedup/sort runs on plain integers instead of device-side uniques.
    """
    cpp = cpp_worker_lru_module()
    if cpp is not None:
        selected, missed = cpp.group_pages_by_request(
            page_ids, remote_pages, token_to_req, is_valid, num_requests
        )
        return selected, missed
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


def admit_worker_pages(
    *,
    layer_name: str,
    num_requests: int,
    request_ids: Sequence[str | None],
    request_generations: Sequence[int] | None,
    prompt_lens: Sequence[int] | None,
    access_steps: Sequence[int],
    page_ids: torch.Tensor,
    remote_pages: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    tokens_per_page: int,
    worker_lru: WorkerKVLRU,
    worker_row: Callable[[str, int, int], Sequence[int]],
    worker_patch: Callable[[WorkerLRURemap], None],
    worker_patch_batch: Callable[[Sequence[WorkerLRURemap]], None] | None,
    group_idx: int,
    resolve_page_keys: Callable[[], Mapping[tuple[str, int], Any]],
    copy_staged_page: Callable[[Any, int], None],
    compact_slot_copy: Callable[[Sequence[int], Sequence[int]], None] | None = None,
    pending_remap_keys: set[tuple[str, int, str, int, int]] | None = None,
    pending_remap_handler: Callable[[WorkerLRURemap, int, int], bool] | None = None,
    resolve_page_slot_map: Callable[[], Mapping[tuple[str, int], int]] | None = None,
) -> None:
    """Run worker-local LRU admission for one layer's split-attention step.

    Args:
        layer_name: Attention layer name; part of the LRU namespace key.
        num_requests: Number of decode requests in this step.
        request_ids: Request id per decode slot; ``None`` slots are skipped.
        request_generations: Generation per decode slot, or None for 0.
        prompt_lens: Prompt length per decode slot; when None it is derived
            from the block-row length.
        access_steps: Pre-materialized per-request access steps (seq lens).
        page_ids: ``[num_tokens, ...]`` selected logical page ids (negative
            entries are sentinels).
        remote_pages: Same layout as ``page_ids``; the remote subset.
        token_to_req: ``[num_tokens]`` decode-request index per token.
        is_valid: ``[num_tokens]`` real-token mask (padding excluded).
        tokens_per_page: Compressed tokens per storage page.
        worker_lru: Worker-local LRU owner of residency state.
        worker_row: Block-row mirror lookup ``(request_id, generation,
            group_idx) -> row``.
        worker_patch: Single-remap block-table patch (fallback path).
        worker_patch_batch: Batched block-table patch; when None each remap
            is patched through ``worker_patch`` individually.
        group_idx: KV-cache group index of the bound namespace.
        resolve_page_keys: Lazily builds the ``(request_id, logical_page_id)
            -> staged page key`` map; called at most once and only when a
            remap actually needs it.
        copy_staged_page: Copies one staged page into the persistent cache:
            ``(page_key, target_block_id)``.
        compact_slot_copy: Batched slot copy for the compact peer-fetch
            layout: ``(source_slots, target_block_ids)``. When provided, the
            staged page list is by contract the CSR-dense concatenation of
            each request's sorted distinct miss pages and compact position
            ``i`` occupies arena slot ``i``, so remaps resolve to slots by
            prefix sum plus binary search, ``resolve_page_keys`` is never
            called, and all of the layer's copies issue as one call. When
            None, remaps resolve through ``resolve_page_keys``/``copy_staged_page``
            per request instead.
        pending_remap_keys: Optional reservation set for remaps that have
            already overwritten their decode block but are waiting for producer
            writeback completion. Reserved victims are excluded from future
            LRU plans until the caller retires them.
        pending_remap_handler: Optional callback for conservation-mode remaps.
            It receives ``(remap, source_slot, access_step)`` and returns
            whether the remap was reserved as pending.
        resolve_page_slot_map: Lazily builds the ``(request_id, logical_page_id)
            -> arena slot`` map for the host-mediated (non-compact) fetch
            layout; consulted only when ``pending_remap_handler`` is set and
            ``compact_slot_copy`` is None, so conservation writebacks keep
            working on the fallback fetch path.
    """
    selected_by_req, miss_by_req = group_pages_by_request(
        page_ids=page_ids,
        remote_pages=remote_pages,
        token_to_req=token_to_req,
        is_valid=is_valid,
        num_requests=num_requests,
    )
    batched_plan = getattr(worker_lru, "admit_plan", None)
    if (
        batched_plan is not None
        and not pending_remap_keys
        and (pending_remap_handler is None)
    ):
        # C++ LRU: the whole per-request sync/touch/plan loop crosses the
        # language boundary once, and the commit crosses once more after the
        # Python-side copies and patches. Namespaces are independent per
        # request, so this is identical to the sequential loop below.
        rows_by_req: list[Sequence[int]] = []
        for req_idx in range(num_requests):
            request_id = request_ids[req_idx]
            if request_id is None:
                rows_by_req.append(())
                continue
            generation = (
                int(request_generations[req_idx])
                if request_generations is not None
                else 0
            )
            rows_by_req.append(worker_row(request_id, generation, group_idx))
        results = batched_plan(
            layer_name=layer_name,
            group_idx=group_idx,
            request_ids=list(request_ids),
            request_generations=(
                [int(g) for g in request_generations]
                if request_generations is not None
                else None
            ),
            prompt_lens=(
                [int(p) for p in prompt_lens] if prompt_lens is not None else None
            ),
            access_steps=[int(s) for s in access_steps],
            block_rows=rows_by_req,
            selected_by_req=selected_by_req,
            miss_by_req=miss_by_req,
            tokens_per_page=tokens_per_page,
        )
        page_key_map: Mapping[tuple[str, int], Any] | None = None
        staged_slots: list[int] = []
        staged_blocks: list[int] = []
        applied_groups: list[tuple[list, int]] = []
        for result in results:
            if not result.remaps:
                continue
            if compact_slot_copy is not None:
                applied = []
                for remap in result.remaps:
                    if remap.compact_slot < 0:
                        # Defensive: plan only emits pages from the miss list.
                        continue
                    staged_slots.append(remap.compact_slot)
                    staged_blocks.append(remap.target_block_id)
                    applied.append(remap)
            else:
                if page_key_map is None:
                    page_key_map = resolve_page_keys()
                applied = []
                for remap in result.remaps:
                    page_key = page_key_map.get(
                        (remap.request_id, remap.logical_page_id)
                    )
                    if page_key is None:
                        # Tolerant semantics: never staged -> skip, no commit.
                        continue
                    copy_staged_page(page_key, remap.target_block_id)
                    applied.append(remap)
            if applied:
                applied_groups.append((applied, result.access_step))
        if compact_slot_copy is not None and staged_slots:
            compact_slot_copy(staged_slots, staged_blocks)
        all_applied: list = []
        all_steps: list[int] = []
        for applied, access_step in applied_groups:
            if worker_patch_batch is not None:
                worker_patch_batch(applied)
            else:
                for remap in applied:
                    worker_patch(remap)
            all_applied.extend(applied)
            all_steps.extend([access_step] * len(applied))
        if all_applied:
            worker_lru.commit_batch(all_applied, all_steps)
        return
    if compact_slot_copy is not None:
        # CSR-dense base per request: the staged pages of requests 0..r-1
        # precede request r's pages in the compact array. Both sides derive
        # from the same sorted distinct miss pages, so the bases are pure
        # host-side prefix sums.
        slot_bases: list[int] = []
        running = 0
        for missed in miss_by_req:
            slot_bases.append(running)
            running += len(missed)

    def _patch_and_commit(applied: Sequence[WorkerLRURemap], access_step: int) -> None:
        if worker_patch_batch is not None:
            worker_patch_batch(applied)
        else:
            for remap in applied:
                worker_patch(remap)
        worker_lru.commit(applied, access_step=access_step)

    page_key_map: Mapping[tuple[str, int], Any] | None = None
    page_slot_map: Mapping[tuple[str, int], int] | None = None
    staged_slots: list[int] = []
    staged_blocks: list[int] = []
    pending: list[tuple[list[WorkerLRURemap], int]] = []
    for req_idx in range(num_requests):
        request_id = request_ids[req_idx]
        if request_id is None:
            continue
        generation = (
            int(request_generations[req_idx]) if request_generations is not None else 0
        )
        access_step = int(access_steps[req_idx])
        row = worker_row(request_id, generation, group_idx)
        if prompt_lens is not None:
            prompt_len = int(prompt_lens[req_idx])
        else:
            prompt_len = len(row) * tokens_per_page
        worker_lru.sync_row(
            request_id=request_id,
            request_generation=generation,
            layer_name=layer_name,
            group_idx=group_idx,
            block_row=row,
            prompt_len=prompt_len,
            tokens_per_page=tokens_per_page,
            access_step=access_step,
        )
        selected_pages = selected_by_req[req_idx]
        miss_pages = miss_by_req[req_idx]
        worker_lru.touch(
            request_id=request_id,
            request_generation=generation,
            layer_name=layer_name,
            group_idx=group_idx,
            logical_page_ids=selected_pages,
            access_step=access_step,
        )
        pinned_pages = (
            [
                pending_victim
                for (
                    pending_request_id,
                    pending_generation,
                    pending_layer_name,
                    pending_group_idx,
                    pending_victim,
                ) in pending_remap_keys
                if (
                    pending_request_id == request_id
                    and pending_generation == generation
                    and pending_layer_name == layer_name
                    and pending_group_idx == group_idx
                )
            ]
            if pending_remap_keys
            else []
        )
        remaps, _transient = worker_lru.plan(
            request_id=request_id,
            request_generation=generation,
            layer_name=layer_name,
            group_idx=group_idx,
            miss_page_ids=miss_pages,
            selected_page_ids=selected_pages,
            access_step=access_step,
            pinned_page_ids=pinned_pages,
        )
        if not remaps:
            continue
        if compact_slot_copy is not None:
            base = slot_bases[req_idx]
            applied = []
            for remap in remaps:
                position = bisect_left(miss_pages, remap.logical_page_id)
                if (
                    position >= len(miss_pages)
                    or miss_pages[position] != remap.logical_page_id
                ):
                    # Same tolerant semantics as a missing page key: plan
                    # only emits pages from miss_pages, so this is defensive.
                    continue
                if pending_remap_handler is not None:
                    pending_remap_handler(
                        remap,
                        base + position,
                        access_step,
                    )
                    continue
                staged_slots.append(base + position)
                staged_blocks.append(remap.target_block_id)
                applied.append(remap)
            if applied:
                pending.append((applied, access_step))
            continue
        if page_key_map is None:
            page_key_map = resolve_page_keys()
        applied = []
        for remap in remaps:
            page_key = page_key_map.get((remap.request_id, remap.logical_page_id))
            if page_key is None:
                # Tolerant semantics: a remap whose staged page never
                # materialized is skipped rather than installed incorrectly,
                # and is left out of the commit so LRU state, block table, and
                # persistent cache stay mutually consistent.
                continue
            if pending_remap_handler is not None:
                # Conservation: even the host-mediated fetch path must route
                # evictions through the writeback handler — a direct patch
                # would drop a decode-owned (row -2) victim without returning
                # its ownership, and the next fetch of that page faults
                # UKV_FAULT_ROW_OWNED_BY_DECODE on the producer.
                if page_slot_map is None:
                    page_slot_map = (
                        resolve_page_slot_map()
                        if resolve_page_slot_map is not None
                        else {}
                    )
                slot = page_slot_map.get((remap.request_id, remap.logical_page_id))
                if slot is None:
                    continue
                pending_remap_handler(remap, slot, access_step)
                continue
            copy_staged_page(page_key, remap.target_block_id)
            applied.append(remap)
        if not applied:
            continue
        _patch_and_commit(applied, access_step)
    if compact_slot_copy is None:
        return
    if pending_remap_handler is not None:
        return
    if staged_slots:
        compact_slot_copy(staged_slots, staged_blocks)
    for applied, access_step in pending:
        _patch_and_commit(applied, access_step)
