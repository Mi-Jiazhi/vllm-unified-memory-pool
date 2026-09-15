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
  position ``i`` occupies slot ``i`` within its partition, so a remap resolves by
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
import threading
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
_DRAIN_DEBUG = os.environ.get("UNIFIED_KV_DRAIN_DEBUG") == "1"
# Two buckets, because the two drain kinds measure unrelated things and a
# combined average is dominated by the wrong one. "layer" (full=False) waits
# only until the worker ENQUEUED its copies — host queueing delay, which is what
# the admission pipeline's shape controls. "step" (full=True, one per live
# partition at the step boundary) waits out cudaEventSynchronize, i.e. until the
# GPU has drained everything queued ahead of those copies.
#
# Percentiles over a window, not a cumulative mean: the first drain of a run
# blocks through peer-fetch negotiation and lands at ~76.8 SECONDS. Spread over
# 39k samples that single outlier contributed ~1970us of a 2700us "average",
# i.e. 73% of the number, and its magnitude varies per run — which made the mean
# useless for comparing two arms.
_drain_windows: dict[str, list[int]] = {"layer": [], "step": []}
_DRAIN_LOG_EVERY = 500

# Kill switch for the fetch-landed ordering of the admission copies. With "0"
# the worker falls back to ordering them behind the consuming attention (the
# pre-existing behaviour), which is correct but serializes two readers of the
# same staging bytes.
_FETCH_LANDED_ORDERING = (
    os.environ.get("UNIFIED_KV_ADMISSION_FETCH_LANDED", "1") == "1"
)

# Pull the grouping D2H's ordering edge back to the miss-detection kernel.
# submit() runs after the peer-fetch publish has queued four more kernels
# (mark / count / publish / map_staging_token_indices) that the D2H does not
# depend on, so recording the edge there makes the worker wait out GPU work it
# has no dependency on.
#
# Default ON as of 2026-09-02. It was opt-in before because an A/B on
# 2026-08-31 came out inside the noise: the skippable GPU work is ~34us
# (2.6 + 1.4 + 9.9 + 19.9), which was small next to the 270-390us of GPU lag
# the worker was carrying then. Two things have changed since: the grouping now
# runs on the device and copies back ~15KB of CSR instead of 128KB of page
# tensors, so the worker reaches its wait much earlier, and the trace shows the
# grouping kernel still queued behind map_staging_token_indices. Verify with
# `early=` in the ukv-admission process line -- it counts marks CLAIMED versus
# total submits, and a zero there means the mark never reached submit (which is
# indistinguishable from "the edge bought nothing" in the phase numbers alone).
EARLY_INPUTS_READY = (
    os.environ.get("UNIFIED_KV_ADMISSION_EARLY_INPUTS_READY", "1") == "1"
)

# Capture one layer's submit() inputs to a file so the admission worker's host
# phases can be replayed offline instead of through a full P/D benchmark. Set
# UNIFIED_KV_ADMISSION_RECORD to a path; one submit is written to
# "<path>.rank<N>.pt" and every later one is a no-op.
#
# NOT the first submit: early in a run the batch is still filling (the first
# carries num_requests=1) and residency is cold, so the captured task plans zero
# remaps and replaying it times nothing. Skip ahead to a steady-state task and
# require a batch worth measuring. See tests/v1/unified_kv/admission_replay.py.
_RECORD_PATH = os.environ.get("UNIFIED_KV_ADMISSION_RECORD")
_RECORD_SKIP = int(os.environ.get("UNIFIED_KV_ADMISSION_RECORD_SKIP", "2000"))
_RECORD_MIN_REQUESTS = int(
    os.environ.get("UNIFIED_KV_ADMISSION_RECORD_MIN_REQUESTS", "8")
)
_recorded = False
_record_seen = 0


def _record_admission_task(kwargs: dict, tag: int) -> None:
    """Dump one submit()'s inputs; best-effort and never fatal.

    Tensors are moved to host and detached so the file is loadable without a
    GPU. The Python mirror dict and the completion callback are dropped: they
    are the two inputs that cannot be serialized, and the replay harness
    supplies its own.
    """
    global _recorded, _record_seen
    if _recorded:
        return
    # Wait out the warmup and the batch ramp: a task captured before the batch
    # is full plans few or no remaps, which makes the replay silently trivial.
    _record_seen += 1
    if _record_seen <= _RECORD_SKIP:
        return
    if int(kwargs.get("num_requests") or 0) < _RECORD_MIN_REQUESTS:
        return
    payload: dict[str, Any] = {"tag": int(tag)}
    for key, value in kwargs.items():
        if key in ("prepared", "provider", "mirror_requests"):
            continue
        if callable(value):
            continue
        if isinstance(value, torch.Tensor):
            payload[key] = value.detach().to("cpu", copy=True)
        elif isinstance(value, dict):
            payload[key] = dict(value)
        elif isinstance(value, (list, tuple)):
            payload[key] = list(value)
        else:
            payload[key] = value
    # The staging cache lives on `prepared`, not in kwargs, and is the one
    # tensor whose SHAPE the replay needs (its contents are irrelevant: the
    # copy is measured, not verified).
    staging = getattr(kwargs.get("prepared"), "staging_cache", None)
    if isinstance(staging, torch.Tensor):
        payload["staging_cache_shape"] = tuple(staging.shape)
        payload["staging_cache_dtype"] = staging.dtype
    persistent = kwargs.get("persistent_kv_cache")
    if isinstance(persistent, torch.Tensor):
        # Shape/dtype only: a real persistent cache is gigabytes.
        payload.pop("persistent_kv_cache", None)
        payload["persistent_cache_shape"] = tuple(persistent.shape)
        payload["persistent_cache_dtype"] = persistent.dtype
    try:
        rank = torch.distributed.get_rank()
    except Exception:
        rank = 0
    path = Path(f"{_RECORD_PATH}.rank{rank}.pt")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        print(
            f"ukv-admission recorded task tag={tag} "
            f"num_requests={payload.get('num_requests')} "
            f"(after {_record_seen} submits) -> {path}",
            flush=True,
        )
    except Exception as error:  # pragma: no cover - diagnostic path
        print(f"ukv-admission record failed: {error}", flush=True)
    _recorded = True


def _configured_admission_workers() -> int:
    """Lane count for the C++ admission worker; must agree with its own parse.

    Python only needs it to size the pin-core list. Kept clamped identically to
    ``AdmissionWorker::configured_lanes`` so the two never disagree about how
    many threads will exist.
    """
    try:
        value = int(os.environ.get("UNIFIED_KV_ADMISSION_WORKERS", "1"))
    except ValueError:
        return 1
    return max(1, min(value, 8))


ADMISSION_WORKERS = _configured_admission_workers()


def _fetch_landed_waiter_address() -> int:
    """Address of the peer-fetch completion waiter, or 0 when unavailable.

    The admission copies must order behind the arrival of the staging bytes,
    which are written by the peer process's persistent kernel over IPC. That
    kernel is on no stream of ours and never exits, so the edge cannot be a
    CUDA event: it is only observable by polling the shared ``completion_seq``.
    The peer-fetch extension owns that spin kernel and publishes the address
    of a C-linkage entry point; the admission extension (a separate ``.so``
    that cannot link it) calls through the pointer. A missing symbol or a
    failed import just leaves the consumed-event fallback in place.
    """
    if not _FETCH_LANDED_ORDERING:
        return 0
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as _mps_worker,
        )

        ext = _mps_worker.load_extension()
    except Exception:
        return 0
    getter = getattr(ext, "completion_waiter_address", None)
    if getter is None:
        return 0
    try:
        return int(getter())
    except Exception:
        return 0


def _ddebug(*args) -> None:
    if _DRAIN_DEBUG:
        print("ukv-drain:", *args, flush=True)


# Main-thread cost of the deferred mirror replay. Its whole premise is that
# moving the work off the worker is a win; that only holds if the main thread's
# share is smaller than what the worker gave up, so it has to be measured on
# the same footing (UNIFIED_KV_REPLAY_TIMING=1).
_REPLAY_TIMING = os.environ.get("UNIFIED_KV_REPLAY_TIMING") == "1"
_replay_stats = {"calls": 0, "ns": 0, "remaps": 0, "max_ns": 0}
_REPLAY_LOG_EVERY = 100


def _record_replay_timing(ns: int, remaps: int) -> None:
    s = _replay_stats
    s["calls"] += 1
    s["ns"] += ns
    s["remaps"] += remaps
    s["max_ns"] = max(s["max_ns"], ns)
    if s["calls"] % _REPLAY_LOG_EVERY == 0:
        print(
            f"ukv-replay main-thread: n={s['calls']} "
            f"mean={s['ns'] / s['calls'] / 1e6:.3f}ms "
            f"max={s['max_ns'] / 1e6:.3f}ms "
            f"remaps/call={s['remaps'] / s['calls']:.1f}",
            flush=True,
        )
        s.update({"calls": 0, "ns": 0, "remaps": 0, "max_ns": 0})


def _group_pages_launcher_address() -> int:
    """Address of the peer-fetch device-grouping launcher, or 0 if unavailable.

    Tier 2: the per-request page grouping the admission worker needs is the
    same bitmap the peer-fetch module already runs on the GPU for the fetch
    plan. That module owns the kernels and this one is a separate ``.so`` that
    cannot link it, so the address is published and called through a pointer --
    the same arrangement as :func:`_fetch_landed_waiter_address`. A zero here
    just leaves the host-side grouping in service.
    """
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as _mps_worker,
        )

        ext = _mps_worker.load_extension()
    except Exception:
        return 0
    getter = getattr(ext, "group_pages_waiter_address", None)
    if getter is None:
        return 0
    try:
        return int(getter())
    except Exception:
        return 0


def _fetch_landed_inputs(prepared, provider) -> tuple[int, int]:
    """(control_ptr, fetch_seq) for the worker's fetch-landed spin, or (0, 0).

    Both come from the peer-fetch session that published this fetch. A fetch
    satisfied entirely by retained pages carries no sequence, and non
    peer-fetch providers carry no session at all; both fall back to the
    consumed event by returning zero.
    """
    if not _FETCH_LANDED_ORDERING:
        return 0, 0
    fetch_seq = getattr(prepared, "fetch_seq", None)
    if fetch_seq is None:
        return 0, 0
    session = getattr(getattr(prepared, "ticket", None), "session", None)
    if session is None:
        session = getattr(provider, "peer_fetch_session", None)
    control_ptr = getattr(session, "control_ptr", 0)
    if not control_ptr:
        return 0, 0
    return int(control_ptr), int(fetch_seq)


def _record_drain_timing(kind: str, wait_ns: int) -> None:
    window = _drain_windows[kind]
    window.append(wait_ns)
    if len(window) < _DRAIN_LOG_EVERY:
        return
    window.sort()
    n = len(window)
    # trimmed_mean is the headline: the aggregate blocking time per drain is what
    # shows up in step time, and this distribution is heavy-tailed (p99/p50 =
    # 3.4), so a percentile hides changes that are concentrated in the tail while
    # a plain mean is owned by the run's first drain (~76.8s through peer-fetch
    # negotiation). Dropping the top 1% removes that outlier and keeps the rest
    # of the tail, which is where the pipeline's stalls actually live.
    keep = window[: max(1, n - n // 100)]
    print(
        f"ukv-admission drain timing: kind={kind} n={n} "
        f"trimmed_mean={sum(keep) / len(keep) / 1e3:.1f}us "
        f"p50={window[n // 2] / 1e3:.1f}us "
        f"p90={window[n * 9 // 10] / 1e3:.1f}us "
        f"p99={window[min(n - 1, n * 99 // 100)] / 1e3:.1f}us "
        f"max={window[-1] / 1e3:.1f}us",
        flush=True,
    )
    window.clear()


class AdmissionPlanTicket:
    """Main-thread owner of a plan that must be received within its layer."""

    def __init__(
        self,
        pipeline,
        tag,
        prepared,
        layer_name,
        group_idx,
        request_ids,
        request_generations,
        prompt_lens,
        access_steps,
    ) -> None:
        self.pipeline = pipeline
        self.tag = tag
        self.prepared = prepared
        self.layer_name = layer_name
        self.group_idx = group_idx
        self.request_ids = request_ids
        self.request_generations = request_generations
        self.prompt_lens = prompt_lens
        self.access_steps = access_steps
        self.submitted = False
        self.received = False
        self.owner_thread = threading.get_ident()
        self._validated_rows = {}
        self._requests = None

    def _check_thread(self) -> None:
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("admission plan must be consumed on its model thread")

    def wait(self):
        self._check_thread()
        if not self.submitted or self.received:
            raise RuntimeError("admission plan is not awaiting a result")
        worker = self.pipeline._worker
        try:
            result = worker.wait_plan(self.tag)
        except BaseException:
            # Unretired failures retain a native entry and the prepared guard.
            self.received = not worker.has_plan(self.tag)
            raise
        self.received = True
        if (
            worker.plan_completed_count > 0
            and not getattr(self.pipeline, "_plan_thread_logged", False)
        ):
            print(
                f"ukv-admission plan executed: native_tid={worker.plan_worker_tid} "
                f"model_tid={threading.get_native_id()} "
                f"completed={worker.plan_completed_count}",
                flush=True,
            )
            self.pipeline._plan_thread_logged = True
        return result

    def validate_results(self, results, *, requests, row_index_map, row_lens) -> None:
        self._check_thread()
        if not self.received or len(results) != len(self.request_ids):
            raise RuntimeError("invalid admission plan result count or state")
        validated = {}
        for index, (rid, result) in enumerate(
            zip(self.request_ids, results, strict=True)
        ):
            if rid is None:
                if result.remaps or result.row_index != -1 or result.row_length != 0:
                    raise RuntimeError("admission plan assigned a padding request")
                continue
            request = requests.get(rid)
            generation = self.request_generations[index]
            if (
                request is None
                or request.request_generation != generation
                or result.request_id != rid
                or result.request_generation != generation
                or result.access_step != self.access_steps[index]
                or row_index_map.get(rid) != result.row_index
                or not 0 <= result.row_index < len(row_lens)
                or not 0 <= self.group_idx < len(request.block_ids)
            ):
                raise RuntimeError(f"stale admission plan identity for {rid}")
            row = request.block_ids[self.group_idx]
            if (
                len(row) != result.row_length
                or int(row_lens[result.row_index]) != result.row_length
            ):
                raise RuntimeError(f"stale admission plan row for {rid}")
            validated[rid] = (request, generation, result.row_length)
        self._validated_rows = validated
        self._requests = requests

    def validate_remap(self, remap) -> None:
        self._check_thread()
        expected = self._validated_rows.get(remap.request_id)
        if (
            expected is None
            or remap.layer_name != self.layer_name
            or remap.group_idx != self.group_idx
        ):
            raise RuntimeError("admission remap belongs to a different namespace")
        request, generation, length = expected
        if (
            self._requests.get(remap.request_id) is not request
            or request.request_generation != generation
            or remap.request_generation != generation
        ):
            raise RuntimeError("stale admission remap generation")
        row = request.block_ids[self.group_idx]
        victim, incoming = remap.victim_logical_page_id, remap.logical_page_id
        if (
            len(row) != length
            or not 0 <= victim < length
            or not 0 <= incoming < length
            or victim == incoming
            or remap.target_block_id < 0
            or row[victim] != remap.target_block_id
            or row[incoming] >= 0
        ):
            raise RuntimeError("stale admission remap target")

    def finish(self) -> None:
        self._check_thread()
        if self.submitted and not self.received:
            raise RuntimeError("cannot release an unreceived admission plan")
        if self.pipeline._plan_ticket is self:
            self.pipeline._plan_ticket = None
        if getattr(self.prepared, "admission_plan_discard", None) == self.discard:
            self.prepared.admission_plan_discard = None

    def discard(self) -> None:
        self._check_thread()
        if self.submitted and not self.received:
            worker = self.pipeline._worker
            if not worker.has_plan(self.tag):
                self.received = True
                self.finish()
                return
            try:
                worker.discard_plan(self.tag)
            except BaseException:
                self.received = not worker.has_plan(self.tag)
                if self.received:
                    self.finish()
                raise
            self.received = True
        self.finish()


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
        self._worker = module.AdmissionWorker(
            worker_lru, _fetch_landed_waiter_address(),
            _group_pages_launcher_address(),
        )
        self._tag = 0
        self._pending: dict[int, tuple] = {}
        self._plan_ticket: AdmissionPlanTicket | None = None
        self._plan_only = False
        self._last_submit_partition = 0
        # One-off consumed events (non-ring fallback) must stay alive until
        # the drain: the C++ worker stores the raw handle, and a Python-side
        # GC of the event would leave the worker waiting on a destroyed
        # cudaEvent_t.
        self._one_off_consumed_events: list[torch.cuda.Event] = []
        # The runner's request dict, for the deferred mirror replay below.
        self._mirror_requests: dict | None = None

    @property
    def has_pending(self) -> bool:
        return bool(self._pending) or self._plan_ticket is not None

    def mark_inputs_ready(self, layer_name: str) -> None:
        """Record the grouping D2H's ordering edge on the current stream.

        Call right after the miss-detection kernel is queued. ``submit`` then
        consumes this edge instead of recording its own, which would sit behind
        the peer-fetch publish kernels. Marking a layer that never reaches
        ``submit`` is harmless: the ring slot is simply reused, and the layer
        name keeps a later layer from adopting the stale edge.
        """
        self._worker.mark_inputs_ready(layer_name)

    def submit_plan(
        self,
        *,
        prepared,
        page_ids: torch.Tensor,
        remote_pages: torch.Tensor,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        layer_name: str,
        group_idx: int,
        request_ids: Sequence[str | None],
        request_generations: Sequence[int] | None,
        prompt_lens: Sequence[int] | None,
        access_steps: Sequence[int],
        tokens_per_page: int,
        num_requests: int,
        block_table_cpu: torch.Tensor,
        block_table_row_lens: torch.Tensor,
        row_index_map: dict,
        pending_remap_keys: set[tuple[str, int, str, int, int]],
    ) -> AdmissionPlanTicket:
        if self._plan_ticket is not None or self._pending:
            raise RuntimeError("admission pipeline already has an unreceived task")
        self._plan_only = True
        # Mixed batches carry prefill metadata after the decode prefix.
        ids = tuple(request_ids[:num_requests])
        generations = (
            tuple(int(g) for g in request_generations[:num_requests])
            if request_generations is not None
            else (0,) * len(ids)
        )
        prompts = (
            tuple(int(p) for p in prompt_lens[:num_requests])
            if prompt_lens is not None else None
        )
        steps = tuple(int(s) for s in access_steps[:num_requests])
        pins = {}
        for rid, generation, layer, group, page in pending_remap_keys:
            if layer == layer_name and group == group_idx:
                pins.setdefault((rid, generation), []).append(page)
        pinned_by_req = [
            pins.get((rid, generation), []) if rid is not None else []
            for rid, generation in zip(ids, generations, strict=True)
        ]
        self._tag += 1
        ticket = AdmissionPlanTicket(
            self,
            self._tag,
            prepared,
            layer_name,
            group_idx,
            ids,
            generations,
            prompts,
            steps,
        )
        # Install the cleanup owner before the native queue can see the task.
        self._plan_ticket = ticket
        prepared.admission_plan_discard = ticket.discard
        ticket.submitted = True
        try:
            self._worker.submit_plan(
                ticket.tag,
                page_ids,
                remote_pages,
                token_to_req,
                is_valid,
                layer_name,
                group_idx,
                ids,
                generations,
                prompts,
                steps,
                tokens_per_page,
                num_requests,
                prepared.staging_partition,
                block_table_cpu,
                block_table_row_lens,
                row_index_map,
                pinned_by_req,
            )
        except BaseException:
            ticket.submitted = self._worker.has_plan(ticket.tag)
            ticket.discard()
            raise
        return ticket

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

        When the prepared fetch carries a peer-fetch identity (a session
        control block plus this fetch's sequence), the worker orders its
        copies behind the arrival of the staging bytes directly, so they run
        concurrently with the attention that reads the same bytes. Absent
        that identity it falls back to the consumed event, which orders the
        copies behind the attention instead.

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
        _ddebug(
            f"submit tag={self._tag} p={partition} ns={getattr(prepared, 'namespace_id', '?')}"
            f" epoch={getattr(prepared, 'fetch_epoch', '?')} mirror={mirror_mode} "
            f"pending={sorted(self._pending)}"
        )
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
                self._on_admission_complete, self._tag, partition, prepared, provider
            )
        control_ptr, fetch_seq = _fetch_landed_inputs(prepared, provider)
        if _RECORD_PATH is not None and not _recorded:
            _record_admission_task(
                {
                    "prepared": prepared,
                    "page_ids": page_ids,
                    "remote_pages": remote_pages,
                    "token_to_req": token_to_req,
                    "is_valid": is_valid,
                    "persistent_kv_cache": persistent_kv_cache,
                    "layer_name": layer_name,
                    "group_idx": group_idx,
                    "num_requests": num_requests,
                    "request_ids": list(request_ids),
                    "request_generations": (
                        [int(g) for g in request_generations]
                        if request_generations is not None
                        else None
                    ),
                    "prompt_lens": (
                        [int(p) for p in prompt_lens]
                        if prompt_lens is not None
                        else None
                    ),
                    "access_steps": [int(s) for s in access_steps],
                    "block_table_cpu": block_table_cpu,
                    "block_table_gpu": block_table_gpu,
                    "block_table_row_lens": block_table_row_lens,
                    "row_index_map": row_index_map,
                    "tokens_per_page": tokens_per_page,
                    "staging_slot_base": staging_slot_base,
                    "staging_partition": partition,
                },
                self._tag,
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
            partition,
            block_table_cpu,
            block_table_gpu,
            block_table_row_lens,
            row_index_map,
            mirror_requests,
            on_complete,
            control_ptr,
            fetch_seq,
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
        if mirror_mode:
            # Deferred replay applies the staged remaps on this (main) thread;
            # it reaches the mirror through here rather than through a
            # reference the worker would have to hold and drop under the GIL.
            self._mirror_requests = mirror_requests

    def _on_admission_complete(self, tag, partition, prepared, provider) -> None:
        """Worker-thread completion hook: release the arena partition.

        Runs on the admission worker (under the GIL) after its copies are
        known complete — the only thread that can know that without a wait.
        The pending pop is tag-guarded: the slot may already hold a NEWER
        task's entry (the main thread submits ahead of this callback), and
        popping that would orphan the newer task's release — the
        already-owned failure mode. The callback's own entry was then
        necessarily popped by the main thread's drain, so there is nothing
        to pop here; the release itself is idempotent via prepared.released.
        """
        try:
            provider.release_after_host_sync(prepared)
        finally:
            entry = self._pending.get(partition)
            if entry is not None and entry[0] == tag:
                self._pending.pop(partition, None)
            _ddebug(
                f"callback tag={tag} p={partition} released "
                f"pending={sorted(self._pending)}"
            )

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

    def drain(self, partition: int = 0, full: bool = False) -> None:
        """Finish the partition's pending layer: patch, release the arena half.

        Mirror mode, inter-layer (full=False): bind a device-side stream wait
        behind the admission copies (cudaStreamWaitEvent on the persistent
        per-partition event); the host waits only until the worker has
        ENQUEUED the copies, and partition reuse is ordered on the device
        timeline — the worker's commit/mirror-replay/eventSync tail no
        longer gates the drain.

        Mirror mode, step boundary (full=True): wait until the worker's
        completion callback actually ran — mirror replay and commit follow
        the copies record, so the step's patch-visibility rendezvous needs
        full completion, not just the device edge.

        The release bookkeeping is idempotent across this call and the
        worker's completion callback (prepared.released). The non-mirror
        path still consumes the remaps and releases here after full
        completion.
        """
        pending = self._pending.pop(partition, None)
        if pending is None:
            _ddebug(f"drain p={partition} full={full} -> no pending")
            return
        _ddebug(
            f"drain p={partition} full={full} tag={pending[0]} "
            f"ns={getattr(pending[1], 'namespace_id', '?')}"
            f" epoch={getattr(pending[1], 'fetch_epoch', '?')}"
            f" released={getattr(pending[1], 'released', '?')}"
        )
        (
            tag,
            prepared,
            provider,
            mirror_mode,
            worker_patch,
            worker_patch_batch,
        ) = pending
        t0 = time.perf_counter_ns() if _DRAIN_TIMING else 0
        # The release must run even when the wait rethrows (a worker error
        # surfaces here): a skipped release leaves the partition owned, and
        # the next begin_event then fails closed with "already owned".
        # Fault semantics make this safe — the doomed step abandons the
        # partition contents anyway.
        try:
            if mirror_mode and not full:
                self._worker.wait_copies_on_stream(tag)
                t1 = time.perf_counter_ns() if _DRAIN_TIMING else 0
            elif mirror_mode:
                self._worker.wait_callback_done(tag)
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
        finally:
            provider.release_after_host_sync(prepared)
        # The worker has consumed every queued edge for this partition;
        # one-off fallback events may now be collected.
        self._one_off_consumed_events.clear()
        if _DRAIN_TIMING:
            _record_drain_timing("step" if full else "layer", t1 - t0)

    def replay_mirror_patches(self) -> int:
        """Apply the workers' staged block-id mirror patches on this thread.

        The admission workers write the authoritative CPU/GPU block tables
        themselves, but the runner also keeps a Python ``list[list[int]]``
        mirror per request. Mutating that list requires the GIL, and doing so
        on a worker meant holding the interpreter for a whole pybind loop —
        time the main thread could not run, and a point two workers could
        never overlap. The workers now stage the remaps as plain data and this
        applies them, in application order, at the step boundary.

        Safe at this point because nothing between a worker's patch and here
        reads the mirror: the fast admission path reads the block-table
        tensors, and every mirror reader (request add/update, block-table row
        append, patch_block_table_entries) runs at a step boundary after this
        drain. Returns the number of remaps applied.

        The loop itself lives in the extension: a step's worth of remaps spans
        every layer (~2.6k entries at bs=32), and applying them from Python
        cost ~2.1us each against ~0.7us in C++, which put it on the step's
        critical path. The extension also groups them by target row first —
        staging order is by layer, which interleaves rows and makes every
        lookup a miss.
        """
        if not getattr(self._worker, "mirror_replay_deferred", False):
            return 0
        requests = self._mirror_requests
        if requests is None:
            return 0
        t0 = time.perf_counter_ns() if _REPLAY_TIMING else 0
        applied = int(self._worker.replay_mirror_patches(requests))
        if _REPLAY_TIMING and applied:
            _record_replay_timing(time.perf_counter_ns() - t0, applied)
        return applied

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
        # Mirror-mode tasks self-consume (their completion callback runs and
        # no done_ entry is published), so wait on the callback channel —
        # it also covers the done_ error path.
        self._worker.wait_callback_done(tag)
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


def _admission_pin_cores(count: int = 1) -> list[int] | None:
    """Pick `count` CPUs for the admission worker threads, topology-aware.

    Constraints, in order: inside the process's allowed set; on the same
    NUMA node as the calling (main) thread — the worker's hot data (the
    CPU block table) is main-thread-allocated and node-local; on a
    different physical core than the main thread — SMT siblings share a
    core's execution units, so pinning next to a sibling would not
    de-conflict anything; and distinct across sibling worker processes AND
    across this process's own lanes.

    The cross-process choice indexes the sorted target list by the TP rank:
    every worker on a NUMA node derives the same list, so rank-based
    indexing picks distinct cores by construction. (The previous pid-hash
    pick had no coordination: when two ranks' hashes collided, their
    admission threads time-shared one core, the straggling ranks gated
    every allreduce, and decode ran ~2.3x slower for the whole run.)

    With `count` lanes each rank claims a contiguous block of `count`
    indices, so the same argument covers lanes: rank r lane k takes index
    r*count + k, pairwise distinct while world_size*count fits the list.
    At count == 1 the indices, the displacement step, and hence every pick
    are identical to the single-lane scheme.

    Returns fewer entries than requested when the target list is too short;
    the C++ side leaves the surplus lanes unpinned rather than doubling up.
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
        # Ranks occupy indices {rank*count + k, +world_size*count, ...} modulo
        # the list: stepping by world_size*count keeps a displaced rank clear of
        # every other rank's block, so picks stay pairwise distinct even when a
        # rank's own main core forces a lane off its base slot.
        stride = world_size * count
        picks: list[int] = []
        for lane in range(count):
            index = (rank * count + lane) % len(targets)
            pick = targets[index]
            steps = 0
            while (
                _physical_core_of(pick) == main_core or pick in picks
            ) and steps * stride < len(targets):
                index = (index + stride) % len(targets)
                pick = targets[index]
                steps += 1
            if _physical_core_of(pick) == main_core or pick in picks:
                break
            picks.append(pick)
        return picks or None
    # Fallback for un-parallel contexts (tests, tools): keep the old
    # per-process hash but exclude the main core group outright.
    targets = [cpu for cpu in targets if _physical_core_of(cpu) != main_core]
    if not targets:
        return None
    base = os.getpid() % len(targets)
    return [
        targets[(base + lane) % len(targets)]
        for lane in range(min(count, len(targets)))
    ]


def _configure_admission_pin() -> None:
    """Export the topology-aware pin target for the C++ worker threads.

    An explicitly set UNIFIED_KV_ADMISSION_CORE (comma-separated core list,
    a single core number, or "off") always wins; otherwise one core per lane
    is computed and exported, and the C++ threads apply them at startup.
    """
    if os.environ.get("UNIFIED_KV_ADMISSION_CORE"):
        return
    cores = _admission_pin_cores(ADMISSION_WORKERS)
    if not cores:
        return
    os.environ["UNIFIED_KV_ADMISSION_CORE"] = ",".join(str(c) for c in cores)
    if len(cores) < ADMISSION_WORKERS:
        print(
            f"ukv-admission pin: only {len(cores)} distinct cores available "
            f"for {ADMISSION_WORKERS} lanes; the surplus lanes stay unpinned "
            "(sharing a core would stall every rank's allreduce)",
            flush=True,
        )
    print(
        f"ukv-admission pin target: cpu {cores} (pid {os.getpid()}, "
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


def get_conserve_admission_pipeline(worker_lru) -> AdmissionPipeline | None:
    """Select plan-only for eligible conserved fetches, refusing an old binary."""
    if (
        os.environ.get("UNIFIED_KV_ADMISSION_ASYNC", "1") == "0"
        or os.environ.get("UNIFIED_KV_PLACEMENT_CPP", "1") == "0"
    ):
        return None
    module = cpp_worker_lru_module()
    path = getattr(module, "__file__", "<not loaded>")
    worker_class = getattr(module, "AdmissionWorker", None)
    required = (
        "submit_plan",
        "wait_plan",
        "discard_plan",
        "has_plan",
        "plan_completed_count",
        "plan_worker_tid",
    )
    missing = [name for name in required if not hasattr(worker_class, name)]
    if missing:
        raise RuntimeError(
            f"Unified KV conserve plan-only requires a rebuilt extension: {path}; "
            f"missing AdmissionWorker capabilities: {', '.join(missing)}"
        )
    if not isinstance(worker_lru, module.WorkerLru):
        raise RuntimeError(
            f"Unified KV conserve plan-only requires native WorkerLru from {path}"
        )
    pipeline = get_admission_pipeline(worker_lru)
    assert pipeline is not None
    pipeline._plan_only = True
    if not getattr(pipeline, "_conserve_mode_logged", False):
        print(
            f"ukv-admission conserve plan-only: extension={path} "
            f"workers={ADMISSION_WORKERS}",
            flush=True,
        )
        pipeline._conserve_mode_logged = True
    return pipeline


def shutdown_conserve_admission_pipeline() -> None:
    """Retire planner inputs before model shutdown releases their storage."""
    global _ADMISSION_PIPELINE, _ADMISSION_PIPELINE_LRU
    pipeline = _ADMISSION_PIPELINE
    if pipeline is None or not pipeline._plan_only:
        return
    # Stop native submissions and join reads first. An unretired error must
    # retain both the native owner and the prepared callback; do not use finally.
    pipeline._worker.shutdown()
    if pipeline._plan_ticket is not None:
        pipeline._plan_ticket.discard()
    from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

    copy_worker = get_bg_copy_worker()
    if copy_worker is not None:
        copy_worker.drain()
    _ADMISSION_PIPELINE = None
    _ADMISSION_PIPELINE_LRU = None


def assert_no_pending_admission_plan() -> None:
    """Refuse row reuse or archival if a layer failed to join its planner."""
    ticket = getattr(_ADMISSION_PIPELINE, "_plan_ticket", None)
    if ticket is not None:
        ticket.discard()
        raise RuntimeError("unreceived admission plan escaped its layer")


def drain_admission_pipeline() -> None:
    """End-of-step hook: finish any trailing layers' deferred admissions."""
    assert_no_pending_admission_plan()
    if _ADMISSION_PIPELINE is not None:
        for partition in list(_ADMISSION_PIPELINE._pending):
            # The step boundary is a patch-visibility rendezvous: mirror
            # replay and commit follow the copies record, so this needs full
            # completion, not just the device edge.
            _ADMISSION_PIPELINE.drain(partition, full=True)
        # Only after every worker finished can the staged mirror patches be
        # complete; applying them here (rather than on the workers) keeps the
        # GIL out of the admission threads entirely.
        _ADMISSION_PIPELINE.replay_mirror_patches()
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


def accept_worker_remaps(
    *,
    remaps: Sequence[WorkerLRURemap],
    access_step: int,
    pending_remap_handler: Callable[[WorkerLRURemap, int, int], bool],
    compact_slot_base: int | None = None,
    miss_pages: Sequence[int] | None = None,
    page_key_map: Mapping[tuple[str, int], Any] | None = None,
    page_slot_map: Mapping[tuple[str, int], int] | None = None,
) -> None:
    """Offer an already computed plan to the conserved writeback transaction.

    Compact slots are event-relative: synchronous plans resolve them from the
    complete miss list, native plans carry them on each remap. Noncompact
    slots are absolute arena indices. Refused reservations remain transient;
    neither refusal nor acceptance touches the LRU or commits a mapping here.
    """
    for remap in remaps:
        if compact_slot_base is not None:
            if miss_pages is None:
                slot = remap.compact_slot
            else:
                position = bisect_left(miss_pages, remap.logical_page_id)
                if (
                    position >= len(miss_pages)
                    or miss_pages[position] != remap.logical_page_id
                ):
                    continue
                slot = compact_slot_base + position
            if slot < 0:
                continue
        else:
            identity = (remap.request_id, remap.logical_page_id)
            if page_key_map is None or page_key_map.get(identity) is None:
                continue
            slot = page_slot_map.get(identity) if page_slot_map is not None else None
            if slot is None:
                continue
        pending_remap_handler(remap, slot, access_step)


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
        if pending_remap_handler is not None:
            compact_base = None
            if compact_slot_copy is not None:
                compact_base = slot_bases[req_idx]
            else:
                if page_key_map is None:
                    page_key_map = resolve_page_keys()
                if page_slot_map is None and any(
                    page_key_map.get((remap.request_id, remap.logical_page_id))
                    is not None
                    for remap in remaps
                ):
                    page_slot_map = (
                        resolve_page_slot_map()
                        if resolve_page_slot_map is not None
                        else {}
                    )
            accept_worker_remaps(
                remaps=remaps,
                access_step=access_step,
                pending_remap_handler=pending_remap_handler,
                compact_slot_base=compact_base,
                miss_pages=miss_pages,
                page_key_map=page_key_map,
                page_slot_map=page_slot_map,
            )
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
