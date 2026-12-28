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
import itertools
import os
import sys
import threading
import time
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.unified_kv.staging import WorkerStagingWorkspace
from vllm.v1.unified_kv.warm_pins import (
    warm_pin_groups,
    warm_pin_revision,
    warm_pin_tensor_snapshot,
)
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
# Release the staging partition from the admission worker's completion
# callback. Off by default: the callback needs the GIL, which the model thread
# holds between layers, so the worker's next task queued behind the callback
# until the model thread blocked in drain(); drain() releases the partition
# itself either way.
_ADMISSION_COMPLETION_CALLBACK = (
    os.environ.get("UNIFIED_KV_ADMISSION_COMPLETION_CALLBACK", "0") == "1"
)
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

# Kill switch for leaving a steady decode boundary's native writebacks parked
# until the next staging reuse boundary (see drain_admission_pipeline).
_DEFER_STEP_RETIRE = os.environ.get("UNIFIED_KV_DEFER_STEP_RETIRE", "1") == "1"

# Kill switch for retiring a reused staging partition on the device: the next
# fetch's stream waits for the parked writeback's copies instead of the model
# thread blocking until they land (AdmissionWritebackTicket.retire_on_stream).
_STREAM_ORDERED_STAGING_REUSE = (
    os.environ.get("UNIFIED_KV_STREAM_ORDERED_STAGING_REUSE", "1") == "1"
)

# Kill switch for the fetch-landed ordering of the admission copies. With "0"
# the worker falls back to ordering them behind the consuming attention (the
# pre-existing behaviour), which is correct but serializes two readers of the
# same staging bytes.
_FETCH_LANDED_ORDERING = os.environ.get("UNIFIED_KV_ADMISSION_FETCH_LANDED", "1") == "1"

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


def _current_raw_stream(device_index: int) -> int:
    """The current stream's raw handle, without building a Stream wrapper.

    ``torch.cuda.current_stream()`` runs the lazy-init check, resolves the
    device index and then allocates a Python ``Stream`` object, of which the
    native admission API uses only ``.cuda_stream``. That is ~22us per call
    under stack profiling, and this runs once per layer per step on the model
    thread. The raw accessor returns the same handle and skips the wrapper.
    """
    return torch._C._cuda_getCurrentRawStream(device_index)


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


def _group_pages_launcher_address(
    getter_name: str = "group_pages_waiter_address",
) -> int:
    """Address of the peer-fetch device-grouping launcher, or 0 if unavailable.

    Tier 2: the per-request page grouping the admission worker needs is the
    same bitmap the peer-fetch module already runs on the GPU for the fetch
    plan. That module owns the kernels and this one is a separate ``.so`` that
    cannot link it, so the address is published and called through a pointer --
    the same arrangement as :func:`_fetch_landed_waiter_address`. A zero here
    just leaves the host-side grouping in service.

    ``group_pages_counts_waiter_address`` names the variant that also returns
    per-page token counts, which a heat-scoring planner needs.
    """
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as _mps_worker,
        )

        ext = _mps_worker.load_extension()
    except Exception:
        return 0
    getter = getattr(ext, getter_name, None)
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
    if getattr(session, "is_multi_producer", False):
        return 0, 0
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
        if worker.plan_completed_count > 0 and not getattr(
            self.pipeline, "_plan_thread_logged", False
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


@dataclass(frozen=True, slots=True)
class _WritebackRequestMetadata:
    group_idx: int
    ordinals: list[int]
    request_ids: list[str]
    request_generations: list[int]
    producer_ids: list[int]
    row_indices: list[int]
    row_lens: list[int]
    prompt_lens: list[int]
    access_steps: list[int]
    signature: tuple[tuple[str, int, int, int], ...]
    step_token: Any
    owners: tuple


class _PreparedWritebackLayer(NamedTuple):
    layer_name: str
    group_idx: int
    native: Any
    shared_rows: tuple[dict, dict, dict]
    metadata: Any
    provider: Any
    persistent_cache: torch.Tensor
    pipeline: Any
    worker: Any
    session: Any
    ledger: Any
    incarnation: int
    pin_revision: int
    request_sequences: tuple


def get_prepared_writeback_layer(layer_name, metadata, provider, persistent_cache):
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    state = context.additional_kwargs.get("unified_kv_prepared_writeback")
    if state is None or state[0] is not getattr(
        context, "_unified_kv_step_token", None
    ):
        return None
    if state[1] is None:
        # Deferred by prepare_unified_kv_writeback_step: the first layer to
        # ask builds the step's descriptors, before any of its admissions.
        entries = _build_writeback_step_entries(
            context.no_compile_layers, context.attn_metadata
        )
        if not entries:
            context.additional_kwargs.pop("unified_kv_prepared_writeback", None)
            return None
        state = (state[0], entries)
        context.additional_kwargs["unified_kv_prepared_writeback"] = state
    entry = state[1].get(layer_name)
    if (
        entry is None
        or entry.metadata is not metadata
        or entry.provider is not provider
        or entry.persistent_cache is not persistent_cache
        or entry.pin_revision != warm_pin_revision()
        or entry.worker._ledger is not entry.ledger
        or entry.ledger.incarnation != entry.incarnation
        or entry.session is not provider.peer_fetch_session
        or entry.session._closed
        or not entry.session.ready
    ):
        return None
    return entry


_UNRESOLVED = object()
# (attention class, static forward context, its size, attn-metadata layer
# names) -> C4A layers.
_C4A_WRITEBACK_LAYERS: tuple[tuple, list] | None = None


def _c4a_writeback_layers(no_compile_layers, attn_metadata, attention_cls) -> list:
    """C4A ``(name, layer, swa_prefix)`` in ``attn_metadata`` order.

    Both the layer set and the metadata layout are fixed across decode steps,
    so the scan over every attention layer runs once per layout.
    """
    global _C4A_WRITEBACK_LAYERS
    names = tuple(attn_metadata)
    cached = _C4A_WRITEBACK_LAYERS
    if cached is not None:
        cls, layers_dict, size, cached_names = cached[0]
        if (
            cls is attention_cls
            and layers_dict is no_compile_layers
            and size == len(no_compile_layers)
            and cached_names == names
        ):
            return cached[1]
    layers = []
    for name in names:
        layer = no_compile_layers.get(name)
        if isinstance(layer, attention_cls) and layer.compress_ratio == 4:
            layers.append((name, layer, layer.swa_cache_layer.prefix))
    _C4A_WRITEBACK_LAYERS = (
        (attention_cls, no_compile_layers, len(no_compile_layers), names),
        layers,
    )
    return layers


def _writeback_provider_key(provider) -> tuple | None:
    """Provider-dependent cohort key parts, or None if it cannot write back."""
    session = getattr(provider, "peer_fetch_session", None)
    if (
        session is None
        or session._closed
        or not session.ready
        or getattr(session, "is_multi_producer", False)
    ):
        return None
    coordinator = provider.pending_remap_coordinator()
    ledger = getattr(coordinator, "_native_writeback_ledger", None)
    if ledger is None:
        return None
    host_lookup = getattr(provider, "_peer_fetch_request_id_host", None)
    lookup_owner = (
        id(getattr(host_lookup, "__self__", None)),
        id(getattr(host_lookup, "__func__", host_lookup)),
        id(getattr(provider, "_peer_fetch_request_ids", None)),
    )
    return id(session), id(ledger), lookup_owner


_SPLIT_MLA_WRITEBACK_LAYERS: tuple[tuple, list] | None = None


def _split_mla_writeback_layers(no_compile_layers, attn_metadata) -> list:
    """Sparse MLA split-decode ``(name, layer)`` in ``attn_metadata`` order.

    The layers whose FlashMLA sparse impl serves Unified KV split decode
    (DeepSeek V3.2); the scan runs once per layout like the C4A one.
    """
    global _SPLIT_MLA_WRITEBACK_LAYERS
    names = tuple(attn_metadata)
    cached = _SPLIT_MLA_WRITEBACK_LAYERS
    if cached is not None:
        layers_dict, size, cached_names = cached[0]
        if (
            layers_dict is no_compile_layers
            and size == len(no_compile_layers)
            and cached_names == names
        ):
            return cached[1]
    layers = []
    for name in names:
        layer = no_compile_layers.get(name)
        impl = getattr(layer, "impl", None)
        if (
            callable(getattr(impl, "_unified_kv_decoder_for", None))
            and getattr(impl, "kv_cache_dtype", None) == "fp8_ds_mla"
            # A cross-layer KV-sharing layer writes no KV of its own; its
            # anchor is scanned once, so including it would write the same
            # rows back once per sharing layer.
            and getattr(layer, "kv_sharing_target_layer_name", None) is None
        ):
            layers.append((name, layer))
    _SPLIT_MLA_WRITEBACK_LAYERS = (
        (no_compile_layers, len(no_compile_layers), names),
        layers,
    )
    return layers


class _WritebackCandidate(NamedTuple):
    """One decode layer the step preparation builds native descriptors for."""

    layer_name: str
    metadata: Any
    worker_lru: Any
    group_idx: int
    provider: Any
    persistent_cache: torch.Tensor
    request_sequences: tuple
    num_requests: int
    tokens_per_page: int


def _c4a_writeback_candidates(no_compile_layers, attn_metadata) -> list:
    from vllm.models.deepseek_v4.nvidia.flashmla import (
        DeepseekV4FlashMLAAttention,
        _pad_request_sequences,
    )

    # C4A layers share SWA metadata objects, so their request sequences are
    # padded once per distinct object.
    sequences_by_swa: dict[int, tuple] = {}
    candidates = []
    for name, layer, swa_prefix in _c4a_writeback_layers(
        no_compile_layers, attn_metadata, DeepseekV4FlashMLAAttention
    ):
        metadata = attn_metadata[name]
        if metadata is None:
            continue
        swa = attn_metadata.get(swa_prefix)
        if swa is None or swa.num_decodes == 0 or swa.num_prefills:
            continue
        if getattr(swa, "unified_kv_seq_lens_cpu", None) is None:
            continue
        layer._resolve_staging_provider()
        sequences = sequences_by_swa.get(id(swa))
        if sequences is None:
            sequences = _pad_request_sequences(
                swa, swa.num_decodes, layer.compress_ratio
            )
            sequences_by_swa[id(swa)] = sequences
        candidates.append(
            _WritebackCandidate(
                layer.prefix,
                metadata,
                metadata.unified_kv_worker_lru,
                metadata.unified_kv_group_idx,
                layer._remote_staging_provider,
                layer.kv_cache,
                sequences,
                swa.num_decodes,
                metadata.block_size // layer.compress_ratio,
            )
        )
    return candidates


def _split_mla_writeback_candidates(no_compile_layers, attn_metadata) -> list:
    from vllm.v1.unified_kv.staging_registry import (
        get_staging_provider,
        has_staging_provider,
    )

    candidates = []
    for name, layer in _split_mla_writeback_layers(no_compile_layers, attn_metadata):
        layer_metadata = attn_metadata[name]
        ukv = getattr(layer_metadata, "unified_kv", None)
        if ukv is None or ukv.num_decodes == 0 or not has_staging_provider(name):
            continue
        candidates.append(
            _WritebackCandidate(
                name,
                ukv,
                ukv.worker_lru,
                ukv.group_idx,
                get_staging_provider(name),
                layer.kv_cache,
                (
                    ukv.request_ids,
                    ukv.request_generations,
                    ukv.prompt_lens,
                    ukv.seq_lens_cpu,
                ),
                ukv.num_decodes,
                layer_metadata.block_size,
            )
        )
    return candidates


# Device block tables whose native writeback patches go to a sink instead, by
# id(table): (table, sink). A runner with one persistent batch per PP cadence
# phase shares the device tables between phases, so a writeback that finishes
# after another phase took the device rows over must not write them; it still
# patches its phase's host rows, which that phase re-uploads before its next
# step. Nothing reads a sink.
_WRITEBACK_PATCH_SINKS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def set_writeback_patch_sinks(pairs) -> None:
    """Replace the redirected tables with ``(device table, sink)`` pairs."""
    _WRITEBACK_PATCH_SINKS.clear()
    for table, sink in pairs:
        if sink.shape != table.shape or sink.stride() != table.stride():
            raise ValueError("a writeback patch sink must match its table's layout")
        _WRITEBACK_PATCH_SINKS[id(table)] = (table, sink)


def writeback_patch_target(table_gpu):
    """The device table a native writeback for ``table_gpu`` patches."""
    entry = _WRITEBACK_PATCH_SINKS.get(id(table_gpu))
    if entry is None or entry[0] is not table_gpu:
        return table_gpu
    return entry[1]


class _WritebackStepCohort(NamedTuple):
    """One cohort's scanned inputs and native descriptors for a step."""

    candidates: list
    worker_lru: Any
    provider: Any
    session: Any
    ledger: Any
    prepared_groups: list
    pin_revision: int


def _scan_writeback_step_cohorts(no_compile_layers, attn_metadata) -> list:
    """Per-cohort native writeback descriptors for this step.

    Pure host work (no CUDA calls) on state that is quiescent between the
    step-start admission drain and the forward pass — request mirrors, CPU
    block tables, warm pins — and it touches nothing with model-thread
    affinity (the pipeline, the copy worker, its session bind), so it may
    run on the helper thread started by
    :func:`start_unified_kv_writeback_step_prepare`.
    :func:`_bind_writeback_step_cohorts` finishes the model-thread half.
    """
    module = cpp_worker_lru_module()
    if module is None or not hasattr(module, "prepare_writeback_step"):
        return []
    from vllm.v1.unified_kv.replacement import _ARCHIVE_SOURCE_MIRRORS

    candidates = _c4a_writeback_candidates(no_compile_layers, attn_metadata)
    candidates += _split_mla_writeback_candidates(no_compile_layers, attn_metadata)
    cohorts = {}
    # Layers share request sequences (and may share a provider), so those
    # parts of the cohort key are resolved once per distinct object.
    sequence_keys: dict[int, tuple] = {}
    provider_parts: dict[int, tuple | None] = {}
    for candidate in candidates:
        provider = candidate.provider
        provider_part = provider_parts.get(id(provider), _UNRESOLVED)
        if provider_part is _UNRESOLVED:
            provider_part = _writeback_provider_key(provider)
            provider_parts[id(provider)] = provider_part
        if provider_part is None:
            continue
        sequences = candidate.request_sequences
        sequences_key = sequence_keys.get(id(sequences))
        if sequences_key is None:
            sequences_key = tuple(
                tuple(v) if v is not None else None for v in sequences
            )
            sequence_keys[id(sequences)] = sequences_key
        metadata = candidate.metadata
        session_id, ledger_id, lookup_owner = provider_part
        key = (
            id(candidate.worker_lru),
            session_id,
            ledger_id,
            id(metadata.unified_kv_mirror_requests),
            id(metadata.unified_kv_row_index_map),
            lookup_owner,
            candidate.num_requests,
            sequences_key,
        )
        cohorts.setdefault(key, []).append(candidate)
    scanned = []
    for cohort in cohorts.values():
        first = cohort[0]
        provider = first.provider
        session = provider.peer_fetch_session
        ledger = provider.pending_remap_coordinator()._native_writeback_ledger
        ids, generations, prompts, steps = first.request_sequences
        num_requests = first.num_requests
        ordinals, active_ids, active_generations, producer_ids = [], [], [], []
        active_prompts = [] if prompts is not None else None
        active_steps = []
        for ordinal, rid in enumerate(ids[:num_requests]):
            if rid is None:
                continue
            ordinals.append(ordinal)
            active_ids.append(rid)
            active_generations.append(int(generations[ordinal]) if generations else 0)
            producer_ids.append(provider.peer_fetch_request_id(rid))
            if active_prompts is not None:
                active_prompts.append(int(prompts[ordinal]))
            active_steps.append(int(steps[ordinal]))
        pin_revision, pins = warm_pin_tensor_snapshot()
        groups = [
            (
                c.layer_name,
                c.group_idx,
                c.tokens_per_page,
                c.metadata.unified_kv_block_table_cpu,
                writeback_patch_target(c.metadata.unified_kv_block_table_gpu),
                c.metadata.unified_kv_block_table_row_lens,
                c.persistent_cache,
            )
            for c in cohort
        ]
        prepared_groups = module.prepare_writeback_step(
            active_ids,
            active_generations,
            producer_ids,
            ordinals,
            active_prompts,
            active_steps,
            num_requests,
            first.metadata.unified_kv_mirror_requests,
            first.metadata.unified_kv_row_index_map,
            _ARCHIVE_SOURCE_MIRRORS,
            pins,
            groups,
        )
        scanned.append(
            _WritebackStepCohort(
                cohort,
                first.worker_lru,
                provider,
                session,
                ledger,
                prepared_groups,
                pin_revision,
            )
        )
    return scanned


def _bind_writeback_step_cohorts(scanned: list[_WritebackStepCohort]) -> dict:
    """Package scanned cohorts into per-layer entries (model thread only).

    The pipeline and the native copy worker are thread-affine, so their
    lookup and the session bind run here, on the model thread, whether the
    scan ran inline or on the prepare helper thread.
    """
    from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

    entries = {}
    for cohort in scanned:
        pipeline = get_conserve_admission_pipeline(cohort.worker_lru)
        worker = get_bg_copy_worker()
        if pipeline is None or worker is None:
            continue
        worker.bind_session(
            cohort.session,
            cohort.provider.pending_remap_coordinator(),
            pipeline.worker_lru,
            cohort.candidates[0].persistent_cache.device.index,
        )
        incarnation = cohort.ledger.incarnation
        for c, (native, shared) in zip(
            cohort.candidates, cohort.prepared_groups, strict=True
        ):
            entries[c.layer_name] = _PreparedWritebackLayer(
                c.layer_name,
                c.group_idx,
                native,
                shared,
                c.metadata,
                c.provider,
                c.persistent_cache,
                pipeline,
                worker,
                cohort.session,
                cohort.ledger,
                incarnation,
                cohort.pin_revision,
                c.request_sequences,
            )
    return entries


def _build_writeback_step_entries(no_compile_layers, attn_metadata) -> dict:
    """Inline (model-thread) scan + bind of the step's writeback descriptors."""
    return _bind_writeback_step_cohorts(
        _scan_writeback_step_cohorts(no_compile_layers, attn_metadata)
    )


# Set UNIFIED_KV_WRITEBACK_ASYNC_PREPARE=1 to overlap the step-boundary
# writeback prepare with input preprocessing. Off by default: on a decode
# step whose model thread saturates the GIL, the helper's per-request Python
# churn steals model-thread time and costs more than the overlap saves
# (24K bs16 A/B: +0.3-1.3ms ITL).
_ASYNC_PREPARE = os.environ.get("UNIFIED_KV_WRITEBACK_ASYNC_PREPARE", "0") == "1"
# Set UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 to build the step's writeback
# descriptors at the first layer that uses them instead of before the
# forward, so the build overlaps the GPU running the layers ahead of it.
_LAZY_PREPARE = os.environ.get("UNIFIED_KV_WRITEBACK_LAZY_PREPARE", "0") == "1"
# Set UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1 to run the per-layer native
# writeback submission on a Python helper thread. Default OFF ("0"): in C++
# submit_prepared_writeback already releases the GIL and hands off to the C++
# lane queue in ~35 us, whereas Python Queue.put + Event.wait costs ~130 us/layer
# of GIL contention (+3.7 ms/stage) and creates cross-TP-rank host skew!
_ASYNC_SUBMIT = os.environ.get("UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT", "0") == "1"
# (attn_metadata identity, thread, result slot) of the in-flight helper.
_pending_writeback_prepare: tuple[object, threading.Thread, dict] | None = None


def _run_writeback_step_prepare(no_compile_layers, attn_metadata, slot) -> None:
    try:
        slot["cohorts"] = _scan_writeback_step_cohorts(no_compile_layers, attn_metadata)
    except BaseException as error:
        slot["error"] = error


def start_unified_kv_writeback_step_prepare(no_compile_layers, attn_metadata) -> None:
    """Overlap the step-boundary writeback prepare with input preprocessing.

    The prepare is ~1 ms of pure host work on the steady-decode critical
    path; everything it reads is quiescent until the forward pass starts, so
    a helper thread can build the descriptors while the model thread stages
    this step's inputs. prepare_unified_kv_writeback_step joins the helper
    inside the forward context and publishes the result exactly as the
    inline path would; any mismatch or failure falls back to inline.
    """
    global _pending_writeback_prepare
    pending = _pending_writeback_prepare
    if pending is not None:
        # A step aborted between start and join; never leave a stale helper.
        _pending_writeback_prepare = None
        pending[1].join()
    if not _ASYNC_PREPARE:
        return
    from vllm.v1.unified_kv.config import get_unified_kv_config

    config = get_unified_kv_config()
    if not (
        config.split_attention_enabled
        and config.conserve_pool
        and config.worker_page_placement
        and config.worker_placement_fast_path
    ):
        return
    if not isinstance(attn_metadata, dict) or not attn_metadata:
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    if BreakableCUDAGraphCapture.current() is not None:
        return
    module = cpp_worker_lru_module()
    if module is None or not hasattr(module, "prepare_writeback_step"):
        return
    slot: dict = {}
    thread = threading.Thread(
        target=_run_writeback_step_prepare,
        args=(no_compile_layers, attn_metadata, slot),
        name="ukv-wb-prepare",
        daemon=True,
    )
    _pending_writeback_prepare = (attn_metadata, thread, slot)
    thread.start()


def prepare_unified_kv_writeback_step() -> None:
    """Prepare native layer descriptors after input updates, before model execution."""
    # A/B probe (default 0 = off): busy-wait before any prep to measure whether
    # this phase sits on the decode critical path. If TPOT does not move with
    # UKV_INJECT_PREP_SPIN_MS=3, the pre-forward host work has slack.
    spin_ms = float(os.environ.get("UKV_INJECT_PREP_SPIN_MS", "0"))
    if spin_ms > 0:
        deadline = time.perf_counter() + spin_ms / 1e3
        while time.perf_counter() < deadline:
            pass

    from vllm.v1.unified_kv.config import get_unified_kv_config

    config = get_unified_kv_config()
    if not (
        config.split_attention_enabled
        and config.conserve_pool
        and config.worker_page_placement
        and config.worker_placement_fast_path
        and is_forward_context_available()
    ):
        return
    context = get_forward_context()
    context.additional_kwargs.pop("unified_kv_prepared_writeback", None)
    if context.is_profile or not isinstance(context.attn_metadata, dict):
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    if BreakableCUDAGraphCapture.current() is not None:
        return
    module = cpp_worker_lru_module()
    if module is None or not hasattr(module, "prepare_writeback_step"):
        return
    global _pending_writeback_prepare
    pending, _pending_writeback_prepare = _pending_writeback_prepare, None
    token = getattr(context, "_unified_kv_step_token", None)
    if token is None:
        token = object()
        context._unified_kv_step_token = token
    if _LAZY_PREPARE and pending is None:
        context.additional_kwargs["unified_kv_prepared_writeback"] = (token, None)
        return
    entries = None
    if pending is not None:
        pending_metadata, thread, slot = pending
        thread.join()
        if slot.get("error") is not None:
            # The inline rerun below deterministically raises the same error
            # with the model thread's stack if it was not a helper-only race.
            import logging

            logging.getLogger(__name__).warning(
                "async Unified KV writeback prepare failed; retrying inline",
                exc_info=slot["error"],
            )
        elif pending_metadata is context.attn_metadata:
            entries = _bind_writeback_step_cohorts(slot.get("cohorts", []))
    if entries is None:
        entries = _build_writeback_step_entries(
            context.no_compile_layers, context.attn_metadata
        )
    if entries:
        context.additional_kwargs["unified_kv_prepared_writeback"] = (token, entries)


def drain_pending_writeback_submit() -> None:
    """Join an in-flight async writeback submission before stream capture.

    CUDA graph capture with the global error mode is invalidated by CUDA
    calls from other threads, and the helper's native submit records events;
    thread_local mode instead fails the helper's own calls. Capture entry
    points call this first. The join is bounded by the submission itself
    (~100us) and is a no-op outside the submit-to-arm window.
    """
    from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

    worker = get_bg_copy_worker()
    if worker is None:
        return
    join = worker._pending_submit_join
    if join is not None:
        join()


class AdmissionWritebackTicket:
    """Retain prepared inputs until both native readers have retired."""

    is_native_writeback = True

    def __init__(self, pipeline, prepared, worker, provider=None):
        self.pipeline, self.prepared, self.worker = pipeline, prepared, worker
        self.provider = provider
        self.task = None
        self._pending_submit = None
        self.owner_thread = threading.get_ident()

    def _check_thread(self):
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("native admission requires its model thread")

    def _join_pending_submit(self):
        pending = self._pending_submit
        if pending is None:
            return
        self._pending_submit = None
        worker, parked, resubmit = pending
        try:
            self.task = worker.join_prepared_plan(parked, resubmit)
        finally:
            if worker._pending_submit_join == self._join_pending_submit:
                worker._pending_submit_join = None

    def arm(self, timeout_s=30.0):
        self._check_thread()
        self._join_pending_submit()
        if self.prepared.compact_slots:
            self.worker.arm(self.task, _current_raw_stream(self.worker._device))
        # Retirement is deferred to the boundary that actually reuses this
        # staging partition (the next fetch that claims it). Everything the
        # model thread runs in between — the rest of this layer, the FFN —
        # reads none of the task's inputs, so blocking here only hid the
        # background copies behind the model thread instead of overlapping
        # them. The staging space stays reserved until that retirement, so
        # the reuse boundary is the only place it can be handed out.
        self.pipeline._park_writeback(self)

    def retire(self, timeout_s=30.0, *, release=True):
        self._check_thread()
        self._join_pending_submit()
        self.worker.retire(self.task, timeout_s=timeout_s)
        self._finish_retired()
        if release and self.provider is not None and not self.prepared.released:
            # finish() cleared the prepared guard, so the arena will now
            # accept the release; the background reader is proven done.
            # The waits above are that proof, so take the bookkeeping-only
            # release: release_after_current_stream would record a fresh event
            # on the main stream and host-synchronize on it, which drains this
            # layer's attention as well and costs the thread its run-ahead.
            self.provider.release_after_host_sync(self.prepared)

    def retire_on_stream(self, timeout_s=30.0) -> bool:
        """Release the staging partition to the current stream's next writer.

        The stream waits for the copies instead of the host. Only for a
        peer-fetch workspace event, whose next claim is published from this
        stream; returns False, leaving the ticket parked, otherwise.
        """
        self._check_thread()
        self._join_pending_submit()
        prepared, provider = self.prepared, self.provider
        if (
            provider is None
            or prepared.released
            or prepared.fetch_seq is None
            or not isinstance(getattr(provider, "arena", None), WorkerStagingWorkspace)
            or not self.worker.order_staging_reuse(
                self.task,
                _current_raw_stream(self.worker._device),
                timeout_s=timeout_s,
            )
        ):
            return False
        self._finish_retired()
        provider.release_after_current_stream(prepared, stream_ordered_reuse=True)
        return True

    def finish(self):
        self._check_thread()
        self._join_pending_submit()
        if self.task is None:
            raise RuntimeError("native admission registration has no retirement proof")
        if not self.task.terminal_consumed:
            state = self.worker._ledger.task_state(self.task.ticket)
            if not state["inputs_retired"] or not (
                state["cancelled"] or state["gpu_retired"]
            ):
                raise RuntimeError("native admission inputs are still in use")
        self._finish_retired()

    def _finish_retired(self):
        if self.pipeline._plan_ticket is self:
            self.pipeline._plan_ticket = None
        self.pipeline._unpark_writeback(self)
        if self.prepared.admission_plan_discard == self.discard:
            self.prepared.admission_plan_discard = None

    def discard(self):
        self._check_thread()
        self._join_pending_submit()
        if self.task is None:
            raise RuntimeError("native admission registration failed before retirement")
        if not self.task.terminal_consumed:
            state = self.worker._ledger.task_state(self.task.ticket)
            if not state["armed"]:
                self.worker.cancel(self.task, torch.cuda.current_stream().cuda_stream)
        # The caller owns the arena on this path (provider.abort releases it
        # after this returns), so retirement must not release it as well.
        self.retire(30.0, release=False)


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

    # Set when the last step boundary, a steady decode one, left the trailing
    # layers' writebacks parked. Each retires at the reuse of its own staging
    # partition, like any parked writeback.
    _retire_deferred = False

    def __init__(self, worker_lru) -> None:
        module = cpp_worker_lru_module()
        if module is None or not hasattr(module, "AdmissionWorker"):
            raise RuntimeError("AdmissionWorker extension is not available")
        self.worker_lru = worker_lru
        wants_counts = getattr(worker_lru, "wants_token_counts", lambda: False)()
        # The packed grouping returns everything in one D2H; set
        # UNIFIED_KV_GROUPING_PACKED=0 to keep the per-array copies.
        packed_addr = (
            _group_pages_launcher_address("group_pages_packed_waiter_address")
            if os.environ.get("UNIFIED_KV_GROUPING_PACKED", "1") == "1"
            else 0
        )
        # Builds predating the packed grouping lack the keyword.
        packed = {"group_pages_packed_addr": packed_addr} if packed_addr else {}
        self._worker = module.AdmissionWorker(
            worker_lru,
            _fetch_landed_waiter_address(),
            _group_pages_launcher_address(),
            _group_pages_launcher_address("group_pages_counts_waiter_address")
            if wants_counts
            else 0,
            **packed,
        )
        self._tag = 0
        self._pending: dict[int, tuple] = {}
        self._plan_ticket: AdmissionPlanTicket | None = None
        # Armed native writebacks whose retirement was deferred to the reuse
        # boundary, keyed by the staging partition they still read.
        self._parked: dict[int, list] = {}
        self._plan_only = False
        self._last_submit_partition = 0
        # One-off consumed events (non-ring fallback) must stay alive until
        # the drain: the C++ worker stores the raw handle, and a Python-side
        # GC of the event would leave the worker waiting on a destroyed
        # cudaEvent_t.
        self._one_off_consumed_events: list[torch.cuda.Event] = []
        # The runner's request dict, for the deferred mirror replay below.
        self._mirror_requests: dict | None = None
        # Per-step request tuples are shared by every layer's submit; their
        # list conversions are memoized on the source object.
        self._submit_lists: dict[str, tuple[object, list]] = {}
        # Workers that accept request_key/pins_key cache the step's request
        # identity and each group's pins across submits; keys are never reused.
        submit_doc = getattr(getattr(type(self._worker), "submit", None), "__doc__", "")
        self._keyed_submit = "request_key" in (submit_doc or "")
        self._submit_keys = itertools.count(1)
        self._request_memo: tuple[tuple, int] | None = None
        self._pins_memo: dict[int, tuple] = {}

    def _submit_list(self, name: str, source, convert) -> list | None:
        if source is None:
            return None
        memo = self._submit_lists.get(name)
        if memo is not None and memo[0] is source:
            return memo[1]
        converted = [convert(value) for value in source]
        self._submit_lists[name] = (source, converted)
        return converted

    @property
    def has_pending(self) -> bool:
        return (
            bool(self._pending) or self._plan_ticket is not None or bool(self._parked)
        )

    def _park_writeback(self, ticket) -> None:
        """Hold an armed writeback until its staging partition is reused."""
        partition = int(getattr(ticket.prepared, "staging_partition", 0))
        self._parked.setdefault(partition, []).append(ticket)
        if self._plan_ticket is ticket:
            self._plan_ticket = None

    def _unpark_writeback(self, ticket) -> None:
        partition = int(getattr(ticket.prepared, "staging_partition", 0))
        tickets = self._parked.get(partition)
        if not tickets or ticket not in tickets:
            return
        tickets.remove(ticket)
        if not tickets:
            del self._parked[partition]

    def retire_staging_partition(self, partition: int) -> None:
        """Retire the writebacks still reading one staging partition.

        Called before a fetch claims that partition: the arena refuses to
        re-own a partition whose previous event was not released, so this is
        both the wait and the release point. Writebacks parked on other
        partitions, a deferred step boundary's included, are no dependency of
        this fetch: the per-layer barrier before detect already waits for its
        layer's own previous writeback, and the ledger holds back a submission
        whose predecessor shares its layer, tables or staging.

        The wait itself goes to the device where it can: the fetch claiming
        the partition is published from the current stream, so that stream
        waits for the copies (``retire_on_stream``) and the model thread only
        waits until they are enqueued.
        """
        for ticket in list(self._parked.get(int(partition), ())):
            if not (_STREAM_ORDERED_STAGING_REUSE and ticket.retire_on_stream()):
                ticket.retire()

    def retire_parked_writebacks(self) -> None:
        """Step/teardown boundary: retire every deferred writeback."""
        self._retire_deferred = False
        for tickets in list(self._parked.values()):
            for ticket in list(tickets):
                ticket.retire()

    def retire_deferred_writebacks(self) -> None:
        """Finish the waits a deferred step boundary skipped."""
        self.retire_parked_writebacks()
        from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

        copy_worker = get_bg_copy_worker()
        if copy_worker is not None:
            copy_worker.drain()

    def parked_group_indices(self) -> set[int] | None:
        """Block-table groups parked writebacks may still patch; None if unknown."""
        groups = set()
        for tickets in self._parked.values():
            for ticket in tickets:
                group = getattr(getattr(ticket, "task", None), "group_idx", None)
                if group is None:
                    return None
                groups.add(int(group))
        return groups

    def parked_row_maps(self) -> list | None:
        """Row index maps of the batches parked writebacks patch; None if unknown."""
        row_maps = []
        for tickets in self._parked.values():
            for ticket in tickets:
                row_map = getattr(getattr(ticket, "task", None), "row_map", None)
                if row_map is None:
                    return None
                row_maps.append(row_map)
        return row_maps

    def mark_inputs_ready(self, layer_name: str) -> None:
        """Record the grouping D2H's ordering edge on the current stream.

        Call right after the miss-detection kernel is queued. ``submit`` then
        consumes this edge instead of recording its own, which would sit behind
        the peer-fetch publish kernels. Marking a layer that never reaches
        ``submit`` is harmless: the ring slot is simply reused, and the layer
        name keeps a later layer from adopting the stale edge.
        """
        self._worker.mark_inputs_ready(layer_name)

    def _writeback_request_metadata(
        self,
        *,
        provider,
        metadata,
        group_idx,
        request_ids,
        request_generations,
        prompt_lens,
        access_steps,
        tokens_per_page,
        num_requests,
        block_table_cpu,
        block_table_row_lens,
        row_index_map,
    ) -> _WritebackRequestMetadata:
        context = get_forward_context() if is_forward_context_available() else None
        cache = None
        step_token = None
        owners = (
            block_table_cpu,
            block_table_row_lens,
            row_index_map,
            metadata.unified_kv_mirror_requests,
            metadata.unified_kv_block_table_gpu,
            provider.peer_fetch_session,
            getattr(provider, "_peer_fetch_request_ids", None),
        )
        if context is not None:
            step_token = getattr(context, "_unified_kv_step_token", None)
            if step_token is None:
                step_token = object()
                context._unified_kv_step_token = step_token
            state = context.additional_kwargs.get("unified_kv_writeback_requests")
            if state is None or state[0] is not step_token:
                state = (step_token, {})
                context.additional_kwargs["unified_kv_writeback_requests"] = state
            _, cache = state
            key = (
                id(self),
                group_idx,
                tokens_per_page,
                num_requests,
                tuple(id(owner) for owner in owners),
                tuple(request_ids),
                tuple(request_generations) if request_generations is not None else None,
                tuple(prompt_lens) if prompt_lens is not None else None,
                tuple(access_steps),
            )
            cached = cache.get(key)
            if cached is not None:
                return cached
        lengths = (
            block_table_row_lens.numpy()
            if isinstance(block_table_row_lens, torch.Tensor)
            else block_table_row_lens
        )
        ordinals, ids, generations, producer_ids = [], [], [], []
        indices, row_lens, prompts, steps, signature = [], [], [], [], []
        for ordinal, rid in enumerate(request_ids[:num_requests]):
            if rid is None:
                continue
            index = row_index_map[rid]
            if not 0 <= index < len(lengths):
                raise RuntimeError("native admission row index is out of range")
            generation = (
                int(request_generations[ordinal])
                if request_generations is not None
                else 0
            )
            length = int(lengths[index])
            ordinals.append(ordinal)
            ids.append(rid)
            generations.append(generation)
            producer_ids.append(provider.peer_fetch_request_id(rid))
            indices.append(index)
            row_lens.append(length)
            prompts.append(
                int(prompt_lens[ordinal])
                if prompt_lens is not None
                else length * tokens_per_page
            )
            steps.append(int(access_steps[ordinal]))
            signature.append((rid, generation, index, length))
        result = _WritebackRequestMetadata(
            group_idx,
            ordinals,
            ids,
            generations,
            producer_ids,
            indices,
            row_lens,
            prompts,
            steps,
            tuple(signature),
            step_token,
            owners,
        )
        if cache is not None:
            cache[key] = result
        return result

    def submit_writeback(
        self,
        *,
        prepared,
        provider,
        writeback_worker,
        metadata,
        persistent_kv_cache,
        page_ids,
        remote_pages,
        token_to_req,
        is_valid,
        layer_name,
        group_idx,
        request_ids,
        request_generations,
        prompt_lens,
        access_steps,
        tokens_per_page,
        num_requests,
        block_table_cpu,
        block_table_row_lens,
        row_index_map,
        prepared_step=None,
        fused_grouping=None,
    ):
        if self._plan_ticket is not None or self._pending:
            raise RuntimeError("admission pipeline already has an unretired task")
        self._plan_only = True
        if prepared_step is not None:
            current = get_prepared_writeback_layer(
                layer_name, metadata, provider, persistent_kv_cache
            )
            if prepared_step is not current:
                prepared_step = None
        if prepared.compact_slots and prepared_step is not None:
            if (
                prepared_step.pipeline is not self
                or prepared_step.worker is not writeback_worker
                or prepared_step.group_idx != group_idx
            ):
                raise RuntimeError("prepared writeback belongs to another owner")
            ticket = AdmissionWritebackTicket(
                self, prepared, writeback_worker, provider
            )
            self._plan_ticket = ticket
            prepared.admission_plan_discard = ticket.discard
            whole_pages = getattr(prepared, "whole_pages", None)
            masks = {} if whole_pages is None else {"whole_pages": whole_pages}
            if fused_grouping is not None:
                masks["fused_grouping"] = fused_grouping
            landed = _fetch_landed_inputs(prepared, provider)
            stream = _current_raw_stream(persistent_kv_cache.device.index)

            def sync_submit():
                return writeback_worker.submit_prepared_plan(
                    prepared_step,
                    prepared,
                    self._worker,
                    page_ids,
                    remote_pages,
                    token_to_req,
                    is_valid,
                    stream,
                    landed=landed,
                    **masks,
                )

            try:
                if _ASYNC_SUBMIT:
                    from vllm.compilation.breakable_cudagraph import (
                        BreakableCUDAGraphCapture,
                    )

                    # CUDA capture is per-thread: a helper-thread submission
                    # records its events outside the graph and its concurrent
                    # CUDA calls invalidate the in-flight capture, so capture
                    # regions keep the submission on the capturing thread.
                    if (
                        BreakableCUDAGraphCapture.current() is None
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        # Only the native crossing moves off-thread; the
                        # ledger registration lands at arm/discard, which this
                        # layer always reaches before the next submission.
                        ticket._pending_submit = (
                            writeback_worker,
                            writeback_worker.submit_prepared_plan_async(
                                prepared_step,
                                prepared,
                                self._worker,
                                page_ids,
                                remote_pages,
                                token_to_req,
                                is_valid,
                                stream,
                                landed=landed,
                                **masks,
                            ),
                            sync_submit,
                        )
                        writeback_worker._pending_submit_join = (
                            ticket._join_pending_submit
                        )
                        return ticket
                ticket.task = sync_submit()
                return ticket
            except BaseException:
                if not writeback_worker._closing:
                    self._plan_ticket = None
                    prepared.admission_plan_discard = None
                raise
        coordinator = provider.pending_remap_coordinator()
        writeback_worker.bind_session(
            provider.peer_fetch_session,
            coordinator,
            self.worker_lru,
            persistent_kv_cache.device.index,
        )
        # Native planning snapshots rows only after checking actual predecessor
        # dependencies. The Python planner below reads rows before submission,
        # so only that path still needs the upfront host-completion barrier.
        if not prepared.compact_slots:
            writeback_worker.drain(phase="host_enqueued")
        module = cpp_worker_lru_module()
        request_metadata = self._writeback_request_metadata(
            provider=provider,
            metadata=metadata,
            group_idx=group_idx,
            request_ids=request_ids,
            request_generations=request_generations,
            prompt_lens=prompt_lens,
            access_steps=access_steps,
            tokens_per_page=tokens_per_page,
            num_requests=num_requests,
            block_table_cpu=block_table_cpu,
            block_table_row_lens=block_table_row_lens,
            row_index_map=row_index_map,
        )
        ordinals = request_metadata.ordinals
        ids = request_metadata.request_ids
        generations = request_metadata.request_generations
        indices = request_metadata.row_indices
        row_lens = request_metadata.row_lens
        prompts = request_metadata.prompt_lens
        steps = request_metadata.access_steps
        pins = warm_pin_groups(group_idx)
        warm_pins = [pins.get((rid, gen), ()) for rid, gen in zip(ids, generations)]
        spec = module.WritebackTaskSpec(
            layer_name,
            group_idx,
            int(prepared.fetch_seq or 0),
            prepared.staging_slot_base,
            prepared.staging_slot_count,
            prepared.compact_slots,
            ids,
            generations,
            request_metadata.producer_ids,
            indices,
            row_lens,
            warm_pins,
            block_table_cpu,
            prepared.staging_cache,
            persistent_kv_cache,
        )
        # Identifies the fetch whose bytes these copies read. Without it the
        # worker falls back to ordering them behind the caller's stream.
        spec.control_ptr, spec.fetch_seq = _fetch_landed_inputs(prepared, provider)
        ticket = AdmissionWritebackTicket(self, prepared, writeback_worker, provider)
        self._plan_ticket = ticket
        prepared.admission_plan_discard = ticket.discard
        try:
            args = dict(
                spec=spec,
                table_gpu=writeback_patch_target(metadata.unified_kv_block_table_gpu),
                metadata=metadata,
                request_metadata=request_metadata,
                stream=_current_raw_stream(persistent_kv_cache.device.index),
            )
            if prepared.compact_slots:
                plan = module.WritebackPlanSpec(
                    page_ids,
                    remote_pages,
                    token_to_req,
                    is_valid,
                    num_requests,
                    ordinals,
                    prompts,
                    steps,
                    tokens_per_page,
                    prepared.staging_partition,
                )
                whole_pages = getattr(prepared, "whole_pages", None)
                if whole_pages is not None:
                    # The planner admits only pages staged whole.
                    plan.whole_pages = whole_pages
                ticket.task = writeback_worker.submit_plan(
                    **args,
                    plan=plan,
                    planner=self._worker,
                )
            else:
                if getattr(prepared, "partial_rows", False):
                    raise RuntimeError(
                        "the host writeback planner cannot admit from a fetch "
                        "that staged pages in part"
                    )
                counts = [] if _wants_token_counts(self.worker_lru) else None
                selected, missed = group_pages_by_request(
                    page_ids=page_ids,
                    remote_pages=remote_pages,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    num_requests=num_requests,
                    token_counts=counts,
                )
                slots = {
                    (key.request_id, key.request_generation, key.logical_page_id): slot
                    for key, slot in prepared.resolve_page_slots()
                }
                pending_pins = coordinator.pinned_page_keys
                plans, sources = [], []
                for n, ordinal in enumerate(ordinals):
                    rid, generation = ids[n], generations[n]
                    row = block_table_cpu[indices[n], : row_lens[n]].tolist()
                    identity = dict(
                        request_id=rid,
                        request_generation=generation,
                        layer_name=layer_name,
                        group_idx=group_idx,
                    )
                    self.worker_lru.sync_row(
                        **identity,
                        block_row=row,
                        prompt_len=prompts[n],
                        tokens_per_page=tokens_per_page,
                        access_step=steps[n],
                    )
                    self.worker_lru.touch(
                        **identity,
                        logical_page_ids=selected[ordinal],
                        access_step=steps[n],
                    )
                    pinned = set(spec.warm_pins[n]) | {
                        page
                        for request, gen, layer, group, page in pending_pins
                        if (request, gen, layer, group)
                        == (rid, generation, layer_name, group_idx)
                    }
                    remaps, fallback = self.worker_lru.plan(
                        **identity,
                        miss_page_ids=missed[ordinal],
                        selected_page_ids=selected[ordinal],
                        access_step=steps[n],
                        pinned_page_ids=sorted(pinned),
                        **(
                            {"selected_token_counts": counts[ordinal]}
                            if counts is not None
                            else {}
                        ),
                    )
                    accepted = []
                    for remap in remaps:
                        slot = slots.get((rid, generation, remap.logical_page_id))
                        # This submission's writeback edge is recorded before
                        # the layer's attention, so it cannot order the install
                        # over a victim that attention still reads.
                        if slot is None or getattr(remap, "victim_selected", False):
                            fallback.append(remap.logical_page_id)
                        else:
                            accepted.append(remap)
                            sources.append(slot)
                    plans.append(
                        module.AdmitPlanResult(
                            rid,
                            generation,
                            steps[n],
                            accepted,
                            fallback,
                            indices[n],
                            spec.row_lens[n],
                        )
                    )
                ticket.task = writeback_worker.submit_plans(
                    **args,
                    plans=plans,
                    absolute_source_slots=sources,
                )
            return ticket
        except BaseException:
            if not writeback_worker._closing:
                self._plan_ticket = None
                prepared.admission_plan_discard = None
            raise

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
            if prompt_lens is not None
            else None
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
        if _DRAIN_DEBUG:
            _ddebug(
                f"submit tag={self._tag} p={partition}"
                f" ns={getattr(prepared, 'namespace_id', '?')}"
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
        if mirror_mode and _ADMISSION_COMPLETION_CALLBACK:
            on_complete = functools.partial(
                self._on_admission_complete, self._tag, partition, prepared, provider
            )
        control_ptr, fetch_seq = _fetch_landed_inputs(prepared, provider)
        request_sources = (
            request_ids,
            request_generations,
            prompt_lens,
            access_steps,
            row_index_map,
        )
        request_key = 0
        reuse_request = False
        if self._keyed_submit:
            memo = self._request_memo
            reuse_request = memo is not None and all(
                a is b for a, b in zip(memo[0], request_sources)
            )
            request_key = memo[1] if reuse_request else next(self._submit_keys)
        # A warm page stays pinned until the producer ACKs its release, and for
        # the whole request without conservation: the producer has freed its
        # block, so the local copy is the only one and must never be a victim.
        # Pins depend only on the pin revision and the batch's request order,
        # which usually outlive a step, so they are keyed by content.
        pin_revision = warm_pin_revision()
        pins_memo = self._pins_memo.get(group_idx) if self._keyed_submit else None
        if (
            pins_memo is not None
            and pins_memo[0] == pin_revision
            and pins_memo[1] == request_ids
            and pins_memo[2] == request_generations
        ):
            pins_key = pins_memo[3]
            pin_kwargs = {"pins_key": pins_key} if pins_key else {}
        else:
            pins = warm_pin_groups(group_idx)
            generations = (
                request_generations
                if request_generations is not None
                else (0,) * len(request_ids)
            )
            pinned_by_req = [
                list(pins.get((rid, int(gen)), ())) if rid is not None else []
                for rid, gen in zip(request_ids, generations, strict=True)
            ]
            pins_key = 0
            pin_kwargs = {}
            if any(pinned_by_req):
                pin_kwargs["pinned_by_req"] = pinned_by_req
                if self._keyed_submit:
                    pins_key = next(self._submit_keys)
                    pin_kwargs["pins_key"] = pins_key
        # A repeated request_key makes the worker reuse its cached copies.
        request_args = (
            ([], None, None, [])
            if reuse_request
            else (
                self._submit_list("request_ids", request_ids, lambda rid: rid),
                self._submit_list("generations", request_generations, int),
                self._submit_list("prompt_lens", prompt_lens, int),
                self._submit_list("access_steps", access_steps, int),
            )
        )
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
            *request_args,
            tokens_per_page,
            num_requests,
            staging_slot_base,
            partition,
            block_table_cpu,
            block_table_gpu,
            block_table_row_lens,
            None if reuse_request else row_index_map,
            mirror_requests,
            on_complete,
            control_ptr,
            fetch_seq,
            **pin_kwargs,
            **({"request_key": request_key} if request_key else {}),
        )
        if self._keyed_submit:
            self._request_memo = (request_sources, request_key)
            self._pins_memo[group_idx] = (
                pin_revision,
                request_ids,
                request_generations,
                pins_key,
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
            if _DRAIN_DEBUG:
                _ddebug(f"drain p={partition} full={full} -> no pending")
            return
        if _DRAIN_DEBUG:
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
            f"ukv-admission remaps: n={n} mean={s['remaps'] / n:.1f} max={s['max']}",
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
        f"/sys/devices/system/cpu/cpu{main_cpu}/topology/thread_siblings_list"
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
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        )
        key = frozenset(siblings) if siblings else frozenset({cpu})
        by_physical_core.setdefault(key, cpu)
    targets = sorted(by_physical_core.values())
    main_core = frozenset(main_siblings)

    def _physical_core_of(cpu: int) -> frozenset:
        siblings = _read_cpulist(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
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
    if _ADMISSION_PIPELINE is not None and _ADMISSION_PIPELINE_LRU is worker_lru:
        return _ADMISSION_PIPELINE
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
    """Select and bind plan-only once; shutdown resets the startup configuration."""
    pipeline = _ADMISSION_PIPELINE
    if (
        pipeline is not None
        and _ADMISSION_PIPELINE_LRU is worker_lru
        and getattr(pipeline, "_conserve_mode_logged", False)
    ):
        return pipeline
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
    # Deferred writebacks still own staging space and native inputs; retire
    # them while their executor is alive, before stopping the planner.
    pipeline.retire_parked_writebacks()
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


def _writeback_retire_deferrable() -> bool:
    """Whether parked native writebacks are the boundary's only wait."""
    pipeline = _ADMISSION_PIPELINE
    if (
        not _DEFER_STEP_RETIRE
        or pipeline is None
        or pipeline._pending
        or not pipeline._parked
    ):
        return False
    from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

    worker = get_bg_copy_worker()
    return (
        worker is not None
        and worker._ledger is not None
        and not worker._closed
        and not worker._replays_remaps()
    )


def deferred_writeback_groups() -> set[int] | None:
    """Groups a deferred step boundary's parked writebacks may still patch.

    None means unknown (treat every group as patched).
    """
    pipeline = _ADMISSION_PIPELINE
    if pipeline is None or not pipeline._retire_deferred:
        return set()
    return pipeline.parked_group_indices()


def deferred_writeback_row_maps() -> list | None:
    """Row index maps of the batches a deferred step boundary's parked
    writebacks may still patch.

    None means unknown (treat every batch as patched).
    """
    pipeline = _ADMISSION_PIPELINE
    if pipeline is None or not pipeline._retire_deferred:
        return []
    return pipeline.parked_row_maps()


def retire_deferred_writebacks() -> None:
    """Retire the writebacks a deferred step boundary left parked, if any."""
    pipeline = _ADMISSION_PIPELINE
    if pipeline is not None and pipeline._retire_deferred:
        pipeline.retire_deferred_writebacks()


def drain_admission_pipeline(*, defer_writeback_retire: bool = False) -> bool:
    """End-of-step hook: finish any trailing layers' deferred admissions.

    ``defer_writeback_retire`` is for a boundary that reassigns no block-table
    row (a steady decode step). The trailing layers' native writebacks then
    stay parked until a fetch reuses their staging partitions instead of a
    host wait here; each layer's detect still waits for its own previous
    writeback (``drain_pending_remaps``). Returns whether they were left
    parked.
    """
    assert_no_pending_admission_plan()
    deferred = defer_writeback_retire and _writeback_retire_deferrable()
    if _ADMISSION_PIPELINE is not None:
        if deferred:
            _ADMISSION_PIPELINE._retire_deferred = True
        else:
            # Trailing layers' writebacks were deferred to their reuse
            # boundary, which the step ends before reaching. The step
            # boundary is that boundary for them: retire and release here.
            _ADMISSION_PIPELINE.retire_parked_writebacks()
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
    # The publish-time D-side flips ride the background copy worker's
    # publish_job; their block-table writes must land before the scheduler
    # condenses the batch for the same reason.
    from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

    copy_worker = get_bg_copy_worker()
    if copy_worker is not None:
        if not deferred:
            copy_worker.drain()
        _report_blocked_step(copy_worker)
    return deferred


# How much of a step the model thread spends parked in a blocking writeback
# wait. The per-wait figures alone cannot answer that: tens of thousands of
# ~1 ms waits are a few percent of a step if the steps are long or the waits
# overlap, and the whole of it if the waits are serial. Only a
# boundary-to-boundary difference of a cumulative counter settles it, and it is
# what decides whether shortening the waits can be worth anything at all.
_BLOCKED_STEPS = {
    "prev_ns": None,
    "count": 0,
    "total_ns": 0,
    "worst_ns": 0,
    "metrics": None,
}
_BLOCKED_STEP_WINDOW = 50


def _report_blocked_step(copy_worker) -> None:
    if not os.environ.get("UNIFIED_KV_BLOCKED_STEP_TRACE"):
        return
    ledger = getattr(copy_worker, "_ledger", None)
    if ledger is None:
        return
    now = ledger.blocked_time_ns
    prev = _BLOCKED_STEPS["prev_ns"]
    _BLOCKED_STEPS["prev_ns"] = now
    if prev is None:
        _BLOCKED_STEPS["metrics"] = dict(ledger.snapshot().metrics)
        return
    delta = now - prev
    state = _BLOCKED_STEPS
    state["count"] += 1
    state["total_ns"] += delta
    if delta > state["worst_ns"]:
        state["worst_ns"] = delta
    if state["count"] % _BLOCKED_STEP_WINDOW == 0:
        # The ledger's counters are cumulative: per-step means over the window
        # say how many swaps a step commits and refuses, next to how long the
        # model thread waited for them.
        metrics = dict(ledger.snapshot().metrics)
        last = state["metrics"] or metrics
        state["metrics"] = metrics

        def per_step(name: str) -> float:
            return (metrics[name] - last[name]) / _BLOCKED_STEP_WINDOW

        sys.stderr.write(
            f"ukv-writeback blocked: steps={state['count']} "
            f"mean={state['total_ns'] / state['count'] / 1e6:.3f}ms "
            f"worst={state['worst_ns'] / 1e6:.3f}ms | per step over the last "
            f"{_BLOCKED_STEP_WINDOW}: committed={per_step('committed'):.1f} "
            f"transient_fallbacks={per_step('transient_fallbacks'):.1f} "
            f"descriptor_fallbacks={per_step('descriptor_fallbacks'):.1f} "
            f"waits={per_step('bounded_wait_count'):.2f} "
            f"wait_ms={per_step('bounded_wait_time_ns') / 1e6:.3f} "
            f"pending={metrics['pending']}\n"
        )
        sys.stderr.flush()


def _unique_pages_by_request(
    pages: torch.Tensor,
    token_to_req: torch.Tensor,
    keep_token: torch.Tensor,
    num_requests: int,
    token_counts: list[list[int]] | None = None,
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
        token_counts: When given, filled with ``num_requests`` lists holding
            the number of kept entries per returned page.

    Returns:
        ``num_requests`` sorted lists of distinct page ids.
    """
    num_tokens, width = pages.shape
    req = token_to_req.to(torch.int64).unsqueeze(1).expand(num_tokens, width)
    page = pages.to(torch.int64)
    mask = keep_token.unsqueeze(1) & (page >= 0) & (req >= 0) & (req < num_requests)
    # ``unique`` sorts by key, i.e. by (request, page), so one host transfer
    # plus C-speed span slicing replaces a per-element Python grouping loop.
    flat_keys = (req * _REQ_KEY_STRIDE + page)[mask]
    if token_counts is not None:
        keys, key_counts = torch.unique(flat_keys, return_counts=True)
        keys, flat_counts = keys.cpu(), key_counts.cpu().tolist()
        token_counts.clear()
    else:
        keys, flat_counts = torch.unique(flat_keys).cpu(), None
    if keys.numel() == 0:
        if token_counts is not None:
            token_counts.extend([] for _ in range(num_requests))
        return [[] for _ in range(num_requests)]
    key_reqs = torch.div(keys, _REQ_KEY_STRIDE, rounding_mode="floor")
    flat_pages = (keys - key_reqs * _REQ_KEY_STRIDE).tolist()
    counts = torch.bincount(key_reqs, minlength=num_requests).tolist()
    grouped: list[list[int]] = []
    offset = 0
    for count in counts:
        grouped.append(flat_pages[offset : offset + count])
        if token_counts is not None:
            token_counts.append(flat_counts[offset : offset + count])
        offset += count
    return grouped


def group_pages_by_request(
    *,
    page_ids: torch.Tensor,
    remote_pages: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    num_requests: int,
    token_counts: list[list[int]] | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Aggregate selected and miss pages per request with one device pass.

    Replaces the per-request GPU masked gather plus ``tolist`` (one host
    synchronization each) with a constant number of transfers per layer.
    When the C++ extension is loaded the raw page tensors are copied into
    one pinned staging buffer behind a single stream synchronization and
    the dedup/sort runs on plain integers instead of device-side uniques.

    ``token_counts``, when given, is filled with the number of valid top-k
    slots per selected page, aligned with the selected lists.
    """
    cpp = cpp_worker_lru_module()
    if cpp is not None:
        if token_counts is None:
            selected, missed = cpp.group_pages_by_request(
                page_ids, remote_pages, token_to_req, is_valid, num_requests
            )
            return selected, missed
        selected, missed, counts = cpp.group_pages_by_request(
            page_ids,
            remote_pages,
            token_to_req,
            is_valid,
            num_requests,
            with_counts=True,
        )
        token_counts[:] = counts
        return selected, missed
    num_tokens = token_to_req.shape[0]
    keep = is_valid.to(torch.bool) & (token_to_req >= 0) & (token_to_req < num_requests)
    req = token_to_req.to(torch.int64)
    selected = _unique_pages_by_request(
        page_ids.reshape(num_tokens, -1), req, keep, num_requests, token_counts
    )
    missed = _unique_pages_by_request(
        remote_pages.reshape(num_tokens, -1), req, keep, num_requests
    )
    return selected, missed


def _wants_token_counts(worker_lru) -> bool:
    return bool(getattr(worker_lru, "wants_token_counts", lambda: False)())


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
    if getattr(worker_lru, "token_staging", False):
        # A token-addressed fetch slots only its whole pages, which this
        # host planner cannot tell apart; the native writeback planner can.
        raise RuntimeError(
            "token-addressed staging admits through the native writeback planner only"
        )
    counts_by_req = [] if _wants_token_counts(worker_lru) else None
    selected_by_req, miss_by_req = group_pages_by_request(
        page_ids=page_ids,
        remote_pages=remote_pages,
        token_to_req=token_to_req,
        is_valid=is_valid,
        num_requests=num_requests,
        token_counts=counts_by_req,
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
            **(
                {"selected_counts_by_req": counts_by_req}
                if counts_by_req is not None
                else {}
            ),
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
            **(
                {"selected_token_counts": counts_by_req[req_idx]}
                if counts_by_req is not None
                else {}
            ),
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
