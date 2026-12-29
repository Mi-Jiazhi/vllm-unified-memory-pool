# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Background execution of decode-side writeback staging copies.

General principle: a conservation writeback's decode-side half is three
device copies with strict internal order — victim page into local scratch,
staged incoming page into the victim's pool block, then the descriptor
publish that releases the producer's copy engine. None of them is read by
the current step's attention (per-layer paging means the evicted page cannot
be re-demanded until the *next* step of the *same* layer), so the whole
sequence can run off the decode main thread: a dedicated worker thread with
its own CUDA stream overlaps the copies with the next layers' host work,
and the per-layer barrier (:meth:`NativeCopyWorker.drain`) re-establishes the
happens-before edge before that layer runs again.

Cross-stream ordering, once per job:
  - the job's stream first waits on a main-stream event recorded at submit
    time (the victim bytes and the staged source were produced by
    main-stream kernels or earlier jobs);
  - the main stream later waits on the worker's event before the next fetch
    claims the staging arena (the overwrite reads the staged source) and
    therefore before anything enqueued after it, including the next step's
    attention.

Set ``UNIFIED_KV_WRITEBACK_BG_COPY=0`` to execute jobs inline on the calling
thread (the historical synchronous behaviour; also the only mode usable from
a process without a CUDA context on this thread).
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_BG_COPY_ENABLED = None
# Same switch as the admission extension's mirror replay: refresh the Python
# block-id lists at every retirement instead of when a request leaves the batch.
_MIRROR_REPLAY = os.environ.get("UNIFIED_KV_MIRROR_REPLAY", "0") != "0"


def bg_copy_enabled() -> bool:
    global _BG_COPY_ENABLED
    if _BG_COPY_ENABLED is None:
        import os

        _BG_COPY_ENABLED = os.environ.get("UNIFIED_KV_WRITEBACK_BG_COPY", "1") == "1"
    return _BG_COPY_ENABLED


class BgCopyWorker:
    """Single-threaded executor for deferred writeback staging copies.

    The FIFO is process-global per instance and the jobs of one step's
    layers arrive in layer order, so per-layer ordering is preserved by
    construction. :meth:`drain` is the only synchronization point callers
    need: it returns when every submitted job has *finished executing*
    (device copies enqueued and the publish issued), not merely when it was
    dequeued.
    """

    def __init__(self) -> None:
        self._jobs: queue.Queue[
            tuple[int, torch.cuda.Event | None, Callable[[], None]] | None
        ] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # Lazily created on the worker thread: stream creation needs a CUDA
        # context, which must not be initialized eagerly from an arbitrary
        # import site.
        self._stream: torch.cuda.Stream | None = None
        self._stream_device: int | None = None
        # Event recorded after the newest finished job; the main stream waits
        # on it before re-using the staging arena.
        self._event: torch.cuda.Event | None = None
        self._submitted = 0
        self._finished = 0
        self._idle = threading.Condition(self._lock)
        self._closed = False

    # -- lifecycle ----------------------------------------------------- #

    @property
    def _worker_thread(self) -> threading.Thread:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="ukv-writeback-copy", daemon=True
                )
                self._thread.start()
            return self._thread

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._jobs.put(None)

    def _run(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                return
            device, main_event, job = item
            try:
                if torch.cuda.is_available():
                    # A fresh thread defaults to device 0; in a TP worker the
                    # tensors, streams, and IPC regions live on the rank's
                    # device. Pin it before touching anything.
                    torch.cuda.set_device(device)
                    if self._stream is None or self._stream_device != device:
                        self._stream = torch.cuda.Stream()
                        self._stream_device = device
                    if main_event is not None:
                        # Order the copies after every main-stream kernel
                        # enqueued before submit: the victim bytes in the
                        # pool were produced there.
                        self._stream.wait_event(main_event)
                    with torch.cuda.stream(self._stream):
                        job()
                    event = torch.cuda.Event()
                    event.record(self._stream)
                else:
                    # CPU fallback (unit tests without a CUDA context).
                    job()
                    event = None
                with self._lock:
                    self._event = event
                    self._finished += 1
                    self._idle.notify_all()
            except Exception:
                # The copy/publish sequence is fail-closed upstream: the
                # producer faults on an incomplete descriptor and the decode
                # engine aborts on the drain. Here only record that the job
                # finished so the barrier does not hang on a dead job.
                with self._lock:
                    self._finished += 1
                    self._idle.notify_all()
                logger.exception("UKV writeback background copy failed")

    # -- producer side (decode main thread) ---------------------------- #

    def submit(self, job: Callable[[], None]) -> None:
        """Queue one job; it runs on the worker thread and its own stream.

        The job closure must capture everything it touches; the caller
        guarantees the staging source stays valid until the next
        :meth:`drain`/``wait_event_on_current_stream`` point.
        """
        main_event = self.record_main_stream_event()
        device = (
            torch.cuda.current_device() if torch.cuda.is_available() else -1
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("writeback copy worker is closed")
            self._submitted += 1
        self._jobs.put((device, main_event, job))
        # Start the thread lazily (property access, not a stray expression).
        _ = self._worker_thread

    def record_main_stream_event(self) -> torch.cuda.Event | None:
        """Record the main stream's position for the next job to wait on.

        Called at submit time (after the layer's attention is enqueued), so
        the job's copies are ordered after everything the main stream has
        done so far — including the kernels that produced the victim bytes.
        """
        if not torch.cuda.is_available():
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        return event

    # -- consumer side (decode main thread) ---------------------------- #

    def drain(self, timeout_s: float = 30.0) -> None:
        """Block until every submitted job has finished executing."""
        import time

        _ = self._worker_thread
        end = time.monotonic() + timeout_s
        with self._lock:
            while self._finished < self._submitted:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "writeback background copies did not finish within "
                        f"{timeout_s}s (submitted={self._submitted}, "
                        f"finished={self._finished})"
                    )
                self._idle.wait(remaining)

    def wait_event_on_current_stream(self) -> None:
        """Order the current (main) stream after the newest finished job.

        Required before the next fetch claims the staging arena: the
        deferred overwrite reads the staged source slot, which the next
        fetch would overwrite. Async — never blocks the host.
        """
        with self._lock:
            event = self._event
        if event is not None and torch.cuda.is_available():
            torch.cuda.current_stream().wait_event(event)


class _NativeWritebackTask:
    def __init__(self, spec, metadata, request_metadata=None, shared_rows=None):
        self.ticket = None
        self.terminal_consumed = False
        self.layer_name = spec.layer_name
        self.group_idx = spec.group_idx
        self.requests = metadata.unified_kv_mirror_requests
        self.row_map = metadata.unified_kv_row_index_map
        self.row_lens = metadata.unified_kv_block_table_row_lens
        # The executor writes the permutation straight into this table without
        # the GIL, so it -- not the Python list below -- is the live mapping.
        # Retiring a record re-reads the row from here instead of replaying the
        # returned remaps one at a time.
        self.table_cpu = metadata.unified_kv_block_table_cpu
        if shared_rows is not None:
            self.rows, self.row_spans, self.archives = shared_rows
            return
        from vllm.v1.unified_kv.replacement import _ARCHIVE_SOURCE_MIRRORS

        requests = spec if request_metadata is None else request_metadata
        row_lens = (
            self.row_lens.numpy()
            if isinstance(self.row_lens, torch.Tensor) else self.row_lens
        )
        self.rows = {}
        # Capture row locations before a later step can rebuild the batch.
        self.row_spans = {}
        self.archives = {}
        for rid, generation, index, length in zip(
            requests.request_ids, requests.request_generations,
            requests.row_indices, requests.row_lens, strict=True,
        ):
            request = self.requests.get(rid)
            if (
                request is None
                or request.request_generation != generation
                or self.row_map.get(rid) != index
                or not 0 <= index < len(row_lens)
                or int(row_lens[index]) != length
                or not 0 <= self.group_idx < len(request.block_ids)
                or len(request.block_ids[self.group_idx]) != length
            ):
                raise RuntimeError("native writeback request identity changed")
            self.rows[rid] = request.block_ids[self.group_idx]
            self.row_spans[rid] = (index, length)
            self.archives[rid] = _ARCHIVE_SOURCE_MIRRORS.get(rid)


class _PendingLedgerSubmit:
    """One native prepared-writeback submission parked on a helper thread.

    The native submit crossing (~65us under load, and jittery across ranks)
    sits between this layer's fetch and its attention on the model thread,
    so the whole per-layer critical path pays it serially. The model thread
    builds the ledger task and hands only the bare native call to a helper;
    the helper blocks in the pybind (GIL released) while the model thread
    dispatches attention. Every ledger-state mutation — task registration,
    the uncertain-submission error policy, the retry loop — still happens on
    the model thread, at join time (arm/discard of the same layer).
    """

    __slots__ = ("task", "submission", "error", "done")

    def __init__(self, task) -> None:
        self.task = task
        self.submission = None
        self.error = None
        self.done = threading.Event()


class NativeCopyWorker:
    """Submit native work; replay Python-owned mirrors only on the caller.

    ``BgCopyWorker`` above is the Python reference executor, not the production
    backend. This adapter never sends a callable or Python object to C++.
    """

    is_native = True

    def __init__(self) -> None:
        self._native = None
        self._lru = None
        self._device = None
        self._batches: dict[int, tuple] = {}
        self._sessions: dict[int, object] = {}
        self._ledger = None
        self._coordinator = None
        self._native_tasks: dict[int, _NativeWritebackTask] = {}
        self._layer_tasks: dict[str, set[int]] = {}
        self._step_rows: dict[tuple, tuple[dict, dict, dict]] = {}
        self._step_token = None
        self._step_incarnation = None
        self._submission_owner = None
        self._owner_thread = threading.get_ident()
        self._failure: BaseException | None = None
        self._closed = False
        self._closing = False
        self._submit_helper = None
        self._submit_helper_queue = None
        # Set while a helper-thread submission is in flight; capture entry
        # points join it before capture_begin (global capture error mode is
        # invalidated by the helper's CUDA calls).
        self._pending_submit_join = None

    @staticmethod
    def supports(lru, cache) -> bool:
        from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

        cpp = cpp_worker_lru_module()
        return (
            cpp is not None
            and isinstance(lru, cpp.WorkerLru)
            and cache is not None
            and cache.is_cuda
        )

    def initialize(self, lru, device: int) -> None:
        self._check_error()
        if self._closed:
            raise RuntimeError("native writeback worker is closed")
        if self._native is not None:
            if self._lru is not lru or self._device != device:
                raise RuntimeError(
                    "native writeback worker cannot change LRU or device"
                )
            return
        from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

        cpp = cpp_worker_lru_module()
        if cpp is None or not hasattr(cpp, "WritebackWorker"):
            raise RuntimeError(
                "rebuild unified_kv_lru: native WritebackWorker is missing"
            )
        # Hand the peer-fetch "fetch landed" spinner to the worker so the staged
        # copies can order on their own stream instead of inheriting the model
        # thread's stream queue. Zero disables it and keeps the old edge.
        from vllm.v1.unified_kv.worker_placement import (
            _fetch_landed_waiter_address,
        )

        # Keyword, not positional: the third parameter is `capacity`, and a
        # zeros-only fallback would otherwise be read as a capacity of 0.
        self._native = cpp.WritebackWorker(
            lru, device, fetch_landed_addr=_fetch_landed_waiter_address()
        )
        self._lru = lru
        self._device = device

    def _check_error(self) -> None:
        if self._failure is not None:
            raise RuntimeError(
                "native writeback mirror replay failed"
            ) from self._failure

    def bind_session(self, session, coordinator, worker_lru, device: int) -> None:
        self._check_ledger_thread()
        self._check_error()
        ledger = coordinator._native_writeback_ledger
        if (
            ledger is None
            or session._native_writeback_ledger is not ledger
            or coordinator._native_writeback_session is not session
            or session._closed or not session.ready
        ):
            raise RuntimeError("native writeback requires its READY session owner")
        if self._ledger is not None:
            if self._ledger is not ledger or self._coordinator is not coordinator:
                self.clear_step_cache()
                raise RuntimeError("native writeback worker cannot change ledger")
            if (
                self._step_incarnation is not None
                and self._step_incarnation != ledger.incarnation
            ):
                self.clear_step_cache()
            self.initialize(worker_lru, device)
            return
        if self._batches or self._sessions or self._closing:
            raise RuntimeError("native writeback cannot replace an active backend")
        self.initialize(worker_lru, device)
        descriptor = session._ext.view_bytes(
            session._writeback_descriptor_ptr,
            session.writeback_descriptor_slots
            * session._ext.writeback_descriptor_bytes(),
            device,
        )
        self._native.bind_ledger(ledger, descriptor)
        self.clear_step_cache()
        self._ledger = ledger
        self._coordinator = coordinator
        self._sessions[id(session)] = session

    def _check_ledger_thread(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("native writeback adapter requires its model thread")

    def _check_task(self, task) -> None:
        self._check_ledger_thread()
        if (
            self._ledger is None or task.ticket is None
            or task.ticket.incarnation != self._ledger.incarnation
            or (
                not task.terminal_consumed
                and self._native_tasks.get(task.ticket.sequence) is not task
            )
        ):
            raise RuntimeError("native writeback task belongs to another owner")

    def clear_step_cache(self) -> None:
        """Drop cached views without releasing any live task's owners."""
        self._step_rows.clear()
        self._step_token = None
        self._step_incarnation = None
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if is_forward_context_available():
            extra = get_forward_context().additional_kwargs
            extra.pop("unified_kv_writeback_requests", None)
            extra.pop("unified_kv_decode_request_sequences", None)
            extra.pop("unified_kv_prepared_writeback", None)

    def _new_ledger_task(self, spec, metadata, request_metadata):
        if request_metadata is None or request_metadata.step_token is None:
            return _NativeWritebackTask(spec, metadata, request_metadata)
        incarnation = self._ledger.incarnation
        if (
            self._step_token is not request_metadata.step_token
            or self._step_incarnation != incarnation
        ):
            self._step_rows.clear()
            self._step_token = request_metadata.step_token
            self._step_incarnation = incarnation
        key = (
            request_metadata.group_idx, incarnation, request_metadata.signature,
            tuple(id(owner) for owner in request_metadata.owners),
        )
        shared = self._step_rows.get(key)
        task = _NativeWritebackTask(spec, metadata, request_metadata, shared)
        if shared is None:
            self._step_rows[key] = (task.rows, task.row_spans, task.archives)
        return task

    def _submit_ledger(
        self, spec, metadata, submit, timeout_s, request_metadata=None,
        shared_rows=None,
    ):
        import math
        import time

        self._check_ledger_thread()
        self._check_error()
        if self._ledger is None or self._closing or self._closed:
            raise RuntimeError("native writeback ledger is not accepting")
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= 86400:
            raise ValueError("timeout_s must be finite and in [0, 86400]")
        deadline = time.monotonic() + timeout_s
        # No retirement up front: it would only buy room the ledger is not
        # short of, since a layer holds at most one record, so the table peaks
        # near the layer count and the step boundary clears it. The retry
        # below still retires directly if the ledger does report it is full.
        task = (
            _NativeWritebackTask(spec, metadata, shared_rows=shared_rows)
            if shared_rows is not None
            else self._new_ledger_task(spec, metadata, request_metadata)
        )
        # A throwing native call may already own GPU inputs. Retain its mirrors
        # too until coordinated shutdown establishes that every owner retired.
        self._submission_owner = task
        uncertain_submission = False
        try:
            while True:
                uncertain_submission = True
                submission = submit()
                status = submission.status
                if status == "accepted":
                    task.ticket = submission.ticket
                    self._track_task(task)
                    self._submission_owner = None
                    return task
                if status not in (
                    "replay_required", "predecessor_pending", "task_capacity",
                ):
                    raise RuntimeError(f"native writeback submit: {status}")
                uncertain_submission = False
                before = tuple(self._native_tasks.values())
                self.reap()
                if any(task.terminal_consumed for task in before):
                    continue
                if status == "predecessor_pending":
                    predecessor = submission.predecessor
                    previous = self._native_tasks.get(predecessor.sequence)
                    if previous is None or (
                        previous.ticket.incarnation != predecessor.incarnation
                    ):
                        raise RuntimeError(
                            "native writeback predecessor has no tracked owner"
                        )
                    pending = (previous,)
                    phase = submission.wait_phase
                    if phase not in ("host_enqueued", "inputs_retired"):
                        raise RuntimeError("invalid native writeback predecessor phase")
                else:
                    pending = tuple(self._native_tasks.values())
                    phase = "terminal" if status == "replay_required" else "gpu_retired"
                if not pending:
                    raise RuntimeError("native writeback capacity has no tracked owner")
                # Never wait while this model thread still owes an arm signal.
                if any(
                    not (state["armed"] or state["cancelled"])
                    for state in (
                        self._ledger.task_state(task.ticket) for task in pending
                    )
                ):
                    raise RuntimeError("native writeback predecessor still needs arm")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("native writeback submission timed out")
                self.wait(pending, phase=phase, timeout_s=remaining)
        except BaseException:
            if uncertain_submission:
                # Do not overwrite a possibly accepted task's mirror owners.
                # Already tracked publication prefixes remain replayable.
                self._closing = True
            else:
                self._submission_owner = None
            raise

    def submit_plan(
        self, *, spec, plan, table_gpu, metadata, planner, stream, timeout_s=30.0,
        request_metadata=None,
    ):
        return self._submit_ledger(
            spec, metadata,
            lambda: planner.submit_writeback(
                self._native, spec, table_gpu, plan, stream, timeout_s=0.0,
            ),
            timeout_s, request_metadata=request_metadata,
        )

    def _prepared_plan_submit(
        self, entry, prepared, planner, page_ids, remote_pages, token_to_req,
        is_valid, stream, whole_pages, landed, fused_grouping=None,
    ):
        # Builds predating row masks or fetch-landed inputs lack the keywords;
        # only callers that have them pass them.
        extra = {} if whole_pages is None else {"whole_pages": whole_pages}
        if landed[0]:
            extra.update(control_ptr=landed[0], landed_fetch_seq=landed[1])
        if fused_grouping is not None:
            pointer, pages_cap, flag_len, counts = fused_grouping
            extra.update(
                fused_packed=pointer,
                fused_packed_pages_cap=pages_cap,
                fused_packed_flag_len=flag_len,
                fused_packed_counts=counts,
            )
        return lambda: planner.submit_prepared_writeback(
            self._native, entry.native, prepared.staging_cache,
            int(prepared.fetch_seq or 0), prepared.staging_slot_base,
            prepared.staging_slot_count, page_ids, remote_pages, token_to_req,
            is_valid, prepared.staging_partition, stream, timeout_s=0.0,
            **extra,
        )

    def submit_prepared_plan(
        self, entry, prepared, planner, page_ids, remote_pages, token_to_req,
        is_valid, stream, timeout_s=30.0, whole_pages=None, landed=(0, 0),
        fused_grouping=None,
    ):
        return self._submit_ledger(
            entry, entry.metadata,
            self._prepared_plan_submit(
                entry, prepared, planner, page_ids, remote_pages, token_to_req,
                is_valid, stream, whole_pages, landed, fused_grouping,
            ),
            timeout_s, shared_rows=entry.shared_rows,
        )

    def _submit_helper_main(self) -> None:
        while True:
            item = self._submit_helper_queue.get()
            if item is None:
                return
            pending, submit = item
            try:
                pending.submission = submit()
            except BaseException as error:
                pending.error = error
            pending.done.set()

    def submit_prepared_plan_async(
        self, entry, prepared, planner, page_ids, remote_pages, token_to_req,
        is_valid, stream, whole_pages=None, landed=(0, 0), fused_grouping=None,
    ):
        """Park the native submission on the helper thread; join at arm.

        Runs the ``_submit_ledger`` preamble (acceptance checks, task
        creation, owner retention) on the model thread, then hands only the
        native call over. The caller must pair this with exactly one
        :meth:`join_prepared_plan` before the next submission, which the
        layer flow guarantees (arm or discard of the same layer).
        """
        self._check_ledger_thread()
        self._check_error()
        if self._ledger is None or self._closing or self._closed:
            raise RuntimeError("native writeback ledger is not accepting")
        task = _NativeWritebackTask(
            entry, entry.metadata, shared_rows=entry.shared_rows
        )
        self._submission_owner = task
        pending = _PendingLedgerSubmit(task)
        if self._submit_helper is None:
            import queue

            self._submit_helper_queue = queue.Queue()
            self._submit_helper = threading.Thread(
                target=self._submit_helper_main,
                name="ukv-wb-submit",
                daemon=True,
            )
            self._submit_helper.start()
        self._submit_helper_queue.put((
            pending,
            self._prepared_plan_submit(
                entry, prepared, planner, page_ids, remote_pages, token_to_req,
                is_valid, stream, whole_pages, landed, fused_grouping,
            ),
        ))
        return pending

    def join_prepared_plan(self, pending, resubmit):
        """Apply the ``_submit_ledger`` outcome policy to a parked submission.

        ``resubmit`` is the synchronous prepared-plan call, used when the
        helper's attempt came back unaccepted (replay/predecessor/capacity):
        that attempt registered nothing, so the ordinary submit loop simply
        runs inline and owns the retry/wait policy as before.
        """
        self._check_ledger_thread()
        pending.done.wait()
        if pending.error is not None:
            # Same policy as a ``submit()`` that raised inside
            # ``_submit_ledger``: acceptance is uncertain, so the mirrors stay
            # retained and the worker closes for coordinated shutdown.
            self._closing = True
            raise pending.error
        submission = pending.submission
        if submission.status == "accepted":
            task = pending.task
            task.ticket = submission.ticket
            self._track_task(task)
            self._submission_owner = None
            return task
        self._submission_owner = None
        return resubmit()

    def submit_plans(
        self, *, spec, plans, table_gpu, metadata, stream,
        absolute_source_slots=(), timeout_s=30.0, request_metadata=None,
    ):
        return self._submit_ledger(
            spec, metadata,
            lambda: self._native.submit_native(
                spec, plans, table_gpu, stream, absolute_source_slots,
            ),
            timeout_s, request_metadata=request_metadata,
        )

    def arm(self, task, stream: int) -> None:
        self._check_task(task)
        self._check_error()
        self._native.arm_native(task.ticket, stream)

    def cancel(self, task, stream: int) -> None:
        self._check_task(task)
        if not task.terminal_consumed:
            self._native.cancel_native(task.ticket, stream)

    def _track_task(self, task) -> None:
        sequence = task.ticket.sequence
        self._native_tasks[sequence] = task
        self._layer_tasks.setdefault(task.layer_name, set()).add(sequence)

    def _untrack_task(self, sequence: int):
        task = self._native_tasks.pop(sequence, None)
        if task is None:
            return None
        layer = self._layer_tasks.get(task.layer_name)
        if layer is not None:
            layer.discard(sequence)
            if not layer:
                del self._layer_tasks[task.layer_name]
        return task

    def tasks_for_layer(self, layer_name: str) -> tuple:
        """Tracked tasks of one layer, for the per-layer drain barrier.

        Same scope as the reference coordinator's per-layer barrier
        (:meth:`PendingRemapCoordinator.drain` with ``layer_name``): pages are
        per-layer namespaces, so another layer's pending writeback is not a
        dependency of this layer's detect. Terminal tasks are already
        untracked, and completions of any layer still retire in ``reap``.
        """
        self._check_ledger_thread()
        layer = self._layer_tasks.get(layer_name)
        if not layer:
            return ()
        return tuple(self._native_tasks[sequence] for sequence in layer)

    def wait(self, tasks=None, *, phase="gpu_retired", timeout_s=30.0) -> None:
        import math
        import time

        self._check_ledger_thread()
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= 86400:
            raise ValueError("timeout_s must be finite and in [0, 86400]")
        deadline = time.monotonic() + timeout_s
        targets = tuple(self._native_tasks.values()) if tasks is None else tuple(tasks)
        # Capture a set, not its maximum ticket: unarmed holes can finish later.
        try:
            for task in targets:
                self._check_task(task)
                if task.terminal_consumed:
                    continue
                state = self._ledger.task_state(task.ticket)
                target = "inputs_retired" if state["cancelled"] else phase
                if not state["armed"] and not state["cancelled"] and phase in (
                    "host_enqueued", "gpu_retired", "ack", "terminal",
                ):
                    raise RuntimeError("native writeback task still needs arm")
                self._native.wait_native(
                    task.ticket, phase=target,
                    timeout_s=max(0.0, deadline - time.monotonic()),
                )
        finally:
            # Retiring here would put a cross-language round trip on every
            # per-layer barrier, and nothing between layers reads what it
            # produces. Step boundaries retire instead; the submit path still
            # retires directly when the ledger reports it is out of room.
            # Shutdown is not a step boundary and has no later one, so it
            # keeps retiring here to settle every record it waited on.
            if self._closing:
                self.reap()

    def retire(self, task, timeout_s=30.0) -> None:
        """Wait for both readers with one native call and ownership check."""
        import math

        self._check_task(task)
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= 86400:
            raise ValueError("timeout_s must be finite and in [0, 86400]")
        try:
            if not task.terminal_consumed:
                self._native.wait_staging_both_readers_done(
                    task.ticket, timeout_s=timeout_s)
        finally:
            if self._closing:
                self.reap()

    def order_staging_reuse(self, task, stream: int, timeout_s=30.0) -> bool:
        """Order ``stream`` (a raw handle) behind the task's staging reads.

        Blocks only until the task's copies are enqueued, not until they
        retire. False when the build lacks the native call, the stream is
        capturing, or the task was cancelled or failed; the caller then falls
        back to :meth:`retire`.
        """
        import math

        self._check_task(task)
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= 86400:
            raise ValueError("timeout_s must be finite and in [0, 86400]")
        if task.terminal_consumed:
            return True
        order = getattr(self._native, "order_staging_reuse_on_stream", None)
        if order is None or torch.cuda.is_current_stream_capturing():
            return False
        try:
            return order(task.ticket, stream, timeout_s=timeout_s)
        finally:
            if self._closing:
                self.reap()

    def release_finished(self) -> None:
        """Retire records the executor is done with, at a step boundary."""
        self._check_error()
        if self._ledger is None:
            return
        self.reap()

    def _sync_rows(self, task) -> None:
        """Refresh one record's Python block-id lists from the live table.

        The executor already applied the permutation to the CPU table, so the
        row there is authoritative and reading it whole reproduces every remap
        of the record at once. Only the table-backed prefix is copied: decode
        growth can leave the Python list longer than the committed row.

        A request that has since left the batch is skipped rather than read.
        Its list was already refreshed from the table on the way out (see
        ``gpu_model_runner._snapshot_unified_kv_block_ids``), or the request is
        gone and nothing reads the list again -- while the row at its old index
        may now belong to somebody else, so reading it would import a
        stranger's mapping.
        """
        table = None
        for rid, row in task.rows.items():
            index, length = task.row_spans[rid]
            request = task.requests.get(rid)
            if (
                request is None
                or task.row_map.get(rid) != index
                or request.block_ids[task.group_idx] is not row
                or length > len(row)
            ):
                continue
            if table is None:
                table = task.table_cpu
                if isinstance(table, torch.Tensor):
                    # A numpy view reads the same live memory without a torch
                    # dispatch per row slice.
                    table = table.numpy()
            row[:length] = table[index, :length].tolist()

    def _release_ledger(self) -> None:
        """Retire finished records without replaying their remaps.

        The executor already permuted the table, and the Python block-id lists
        are only read back when a request re-enters the batch, from the copy
        its departure took off the table
        (``gpu_model_runner._snapshot_unified_kv_block_ids``). So they are
        refreshed here only under ``UNIFIED_KV_MIRROR_REPLAY``. What the
        ledger still needs is the release itself: a record pins this caller's
        tensors and the planner's inputs, and dropping the last reference must
        happen on this thread.
        """
        self._check_ledger_thread()
        try:
            released, native_error = self._ledger.release_finished_bulk()
            if released:
                incarnation = self._ledger.incarnation
                for sequence in released:
                    task = self._untrack_task(sequence)
                    if task is None or task.ticket.incarnation != incarnation:
                        raise RuntimeError(
                            "native writeback release has no tracked owner"
                        )
                    if _MIRROR_REPLAY:
                        self._sync_rows(task)
                    task.terminal_consumed = True
            if native_error:
                raise RuntimeError(native_error)
        except BaseException as error:
            self._failure = error
            raise

    def _reap_ledger(self) -> None:
        from vllm.v1.unified_kv.replacement import (
            _ARCHIVE_SOURCE_MIRRORS,
            PendingRemapKey,
            publish_archive_swaps,
        )

        self._check_ledger_thread()
        try:
            # Ready records whose remaps this caller already applied are held
            # back: they linger only until the peer acks, and re-offering one
            # costs a whole batch copy plus a no-op cursor confirmation. Only
            # shutdown needs them, because it reclaims a published-but-
            # unreturned ticket out of the result set below.
            batches = self._ledger.results(pending_only=not self._closing)
            untracked = [
                batch for batch in batches
                if batch.ticket.sequence not in self._native_tasks
            ]
            if untracked:
                owner = self._submission_owner
                if (
                    len(untracked) != 1 or not self._closing or owner is None
                    or untracked[0].ticket.incarnation != self._ledger.incarnation
                    or (owner.ticket is not None and (
                        owner.ticket.incarnation != untracked[0].ticket.incarnation
                        or owner.ticket.sequence != untracked[0].ticket.sequence
                    ))
                ):
                    raise RuntimeError(
                        "native writeback result has no submission owner"
                    )
                # Acceptance can precede a failed return conversion. Such a task
                # may already be published, so replay with its retained owners.
                owner.ticket = untracked[0].ticket
                self._track_task(owner)
                self._submission_owner = None
            native_error = None
            for batch in batches:
                task = self._native_tasks[batch.ticket.sequence]
                self._check_task(task)
                remaps = batch.remaps
                if batch.cancelled or (batch.failed and not batch.published):
                    remaps = []
                request_cursor, archive_cursor = (
                    batch.request_applied, batch.archive_applied,
                )
                # The two stores are absolute, not deltas, so the prior
                # contents cannot make the result wrong; and the ledger
                # already rejects a remap whose page ids leave the row or
                # whose pre-state disagrees (unified_kv_lru.cu:2821-2829).
                # The identity of the row itself is fixed for the whole step:
                # _drain_unified_kv_admission retires every writeback before
                # _update_states may reseat a request.
                # One confirmation for the whole span: the stores are plain
                # list assignments with no throwing call between them, and the
                # owner lookups all happen first, so either the span landed
                # whole or the cursor never moved. The archive half below keeps
                # its per-remap cursor because its publish call can raise.
                pending_rows = remaps[request_cursor:]
                if pending_rows:
                    targets = [
                        (task.rows[remap.request_id], remap)
                        for remap in pending_rows
                    ]
                    for row, remap in targets:
                        row[remap.victim_logical_page_id] = -1
                        row[remap.logical_page_id] = remap.target_block_id
                    request_cursor += len(pending_rows)
                    self._ledger.confirm_result(
                        batch.order, request_cursor, archive_cursor,
                    )
                for remap in remaps[archive_cursor:]:
                    mirror = task.archives[remap.request_id]
                    if (
                        _ARCHIVE_SOURCE_MIRRORS.get(remap.request_id) is not mirror
                        or (mirror is not None and (
                            mirror.request_generation != remap.request_generation
                            or not mirror.valid
                        ))
                    ):
                        raise RuntimeError("native writeback archive owner changed")
                    key = PendingRemapKey(
                        request_id=remap.request_id,
                        request_generation=remap.request_generation,
                        layer_name=remap.layer_name, group_idx=remap.group_idx,
                        incoming_page_id=remap.logical_page_id,
                        victim_page_id=remap.victim_logical_page_id,
                        target_block_id=remap.target_block_id,
                    )
                    publish_archive_swaps((key,), batch.writeback_seq)
                    if mirror is not None and not mirror.valid:
                        raise RuntimeError("native writeback archive replay failed")
                    archive_cursor += 1
                    self._ledger.confirm_result(
                        batch.order, request_cursor, archive_cursor,
                    )
                self._ledger.confirm_result(
                    batch.order, request_cursor, archive_cursor,
                    terminal_consumed=batch.terminal,
                )
                if batch.terminal:
                    task.terminal_consumed = True
                    self._untrack_task(batch.ticket.sequence)
                if batch.failed and native_error is None:
                    native_error = RuntimeError(batch.error)
            # Executor faults do not invalidate later published mirror updates.
            # Mirror application errors still stop immediately at their cursor.
            if native_error is not None:
                raise native_error
        except BaseException as error:
            self._failure = error
            raise

    def submit_batch(
        self,
        *,
        session,
        coordinator,
        keys,
        remaps,
        access_steps,
        source_slots,
        source_cache,
        persistent_cache,
        metadata,
        descriptor_slot,
        layer_index,
        required_fetch_seq,
        writeback_seq,
        entries,
        worker_lru,
    ) -> int:
        if (
            self._ledger is not None
            or getattr(coordinator, "_native_writeback_ledger", None) is not None
        ):
            raise RuntimeError(
                "native ledger requires plan submission, not submit_batch"
            )
        self.initialize(worker_lru, persistent_cache.device.index)
        requests = metadata.unified_kv_mirror_requests
        row_map = metadata.unified_kv_row_index_map
        table_cpu = metadata.unified_kv_block_table_cpu
        table_gpu = metadata.unified_kv_block_table_gpu
        row_lens = metadata.unified_kv_block_table_row_lens
        if any(
            value is None
            for value in (requests, row_map, table_cpu, table_gpu, row_lens)
        ):
            raise RuntimeError(
                "native writeback requires persistent block tables and identities"
            )
        row_indices = []
        for remap in remaps:
            request = requests.get(remap.request_id)
            if (
                request is None
                or request.request_generation != remap.request_generation
            ):
                raise RuntimeError(
                    "native writeback request generation changed before submit"
                )
            row = request.block_ids[remap.group_idx]
            victim, incoming = remap.victim_logical_page_id, remap.logical_page_id
            if not (0 <= victim < len(row) and 0 <= incoming < len(row)):
                raise IndexError("native writeback page is outside request mirror")
            if row[victim] != remap.target_block_id or row[incoming] != -1:
                raise RuntimeError(
                    "native writeback mirror does not match planned remap"
                )
            row_indices.append(row_map.get(remap.request_id, -1))
        parameters = session.native_writeback_parameters(descriptor_slot, writeback_seq)
        ticket = self._native.submit(
            source_cache=source_cache,
            persistent_cache=persistent_cache,
            scratch_cache=coordinator.scratch.buffer,
            remaps=remaps,
            source_slots=source_slots,
            scratch_slots=[entry[4] for entry in entries],
            access_steps=access_steps,
            row_indices=row_indices,
            table_cpu=table_cpu,
            table_gpu=table_gpu,
            row_lens=row_lens.tolist(),
            entries=entries,
            layer_index=layer_index,
            required_fetch_seq=required_fetch_seq,
            stream=torch.cuda.current_stream(persistent_cache.device).cuda_stream,
            **parameters,
        )
        # Keep IPC owners and Python state alive separately from native tasks.
        self._sessions[id(session)] = session
        self._batches[ticket] = (
            coordinator,
            tuple(keys),
            tuple(remaps),
            requests,
            row_map,
            tuple(row_indices),
            writeback_seq,
            descriptor_slot,
            tuple(entries),
        )
        return ticket

    @staticmethod
    def _replays_remaps() -> bool:
        """Whether retiring must walk the remaps instead of re-reading rows.

        Only the producer-location directory needs them: it records where a
        page's original bytes sit on the peer, which the local table cannot
        express, so it has to be told every swap one at a time. With nobody
        tracking that, the table already carries everything, because the
        executor wrote the permutation there.

        This asks whether a directory is registered rather than whether the
        feature is configured on: the directory is what actually needs the
        remaps, and registration is what puts one in play.
        """
        from vllm.v1.unified_kv.replacement import _ARCHIVE_SOURCE_MIRRORS

        return bool(_ARCHIVE_SOURCE_MIRRORS)

    def reap(self) -> None:
        """Receive local publications before accepting producer completions."""
        self._check_error()
        if self._native is None:
            return
        if self._ledger is not None:
            if self._replays_remaps() or self._closing:
                self._reap_ledger()
            else:
                self._release_ledger()
            return
        from vllm.v1.unified_kv.replacement import publish_archive_swaps

        try:
            for ticket in self._native.completed():
                (
                    coordinator,
                    keys,
                    remaps,
                    requests,
                    row_map,
                    row_indices,
                    writeback_seq,
                    descriptor_slot,
                    entries,
                ) = self._batches[ticket]
                # Validate the whole batch before modifying any Python mirror.
                rows = []
                for remap, index in zip(remaps, row_indices, strict=True):
                    request = requests.get(remap.request_id)
                    if (
                        request is None
                        or request.request_generation != remap.request_generation
                        or row_map.get(remap.request_id, -1) != index
                    ):
                        raise RuntimeError("native writeback outlived its request row")
                    row = request.block_ids[remap.group_idx]
                    if (
                        row[remap.victim_logical_page_id] != remap.target_block_id
                        or row[remap.logical_page_id] != -1
                    ):
                        raise RuntimeError(
                            "native writeback mirror changed before replay"
                        )
                    rows.append(row)
                for remap, row in zip(remaps, rows, strict=True):
                    row[remap.victim_logical_page_id] = -1
                    row[remap.logical_page_id] = remap.target_block_id
                coordinator.mark_native_copies_enqueued(keys)
                publish_archive_swaps(keys, writeback_seq)
                self._trace(keys, entries, descriptor_slot, writeback_seq)
                del self._batches[ticket]
        except BaseException as error:
            self._failure = error
            raise

    def reap_completions(self, coordinator, completed) -> None:
        """An ACK can arrive before the worker records its local done event."""
        if self._ledger is not None:
            raise RuntimeError("native writeback ACKs belong to its executor")
        identities = {(slot, seq) for slot, seq, _, _ in completed}
        tickets = [
            ticket
            for ticket, batch in self._batches.items()
            if batch[0] is coordinator and (batch[7], batch[6]) in identities
        ]
        if tickets:
            self._native.drain(max(tickets))
        self.reap()

    @staticmethod
    def _trace(keys, entries, slot, seq) -> None:
        import os

        path = os.environ.get("UNIFIED_KV_WB_TRACE")
        if not path:
            return
        import json
        import time

        with open(path, "a", encoding="utf-8") as output:
            for key, entry in zip(keys, entries, strict=True):
                record = {
                    "ts": time.time(),
                    "kind": "publish",
                    "pid": os.getpid(),
                    "layer": key.layer_name,
                    "slot": slot,
                    "seq": seq,
                    "req": key.request_id,
                    "producer_id": entry[0],
                    "gen": key.request_generation,
                    "victim": key.victim_page_id,
                    "incoming": key.incoming_page_id,
                    "target": key.target_block_id,
                    "observation": "host_replay",
                }
                output.write(json.dumps(record, separators=(",", ":")) + "\n")

    def drain(self, timeout_s: float = 30.0, *, phase="gpu_retired") -> None:
        self._check_error()
        if self._ledger is not None:
            self.wait(phase=phase, timeout_s=timeout_s)
            return
        if self._native is not None:
            self._native.wait_on_stream(
                torch.cuda.current_stream(self._device).cuda_stream,
                timeout_s=timeout_s,
            )
            self.reap()

    def wait_event_on_current_stream(self) -> None:
        self._check_error()
        if self._ledger is not None:
            self.wait()
            return
        if self._native is not None:
            # wait_on_stream waits for the SUBMITTED ticket's record, not a
            # previous job's event or an as-yet unrecorded CUDA event.
            self._native.wait_on_stream(
                torch.cuda.current_stream(self._device).cuda_stream
            )

    def close(self, timeout_s: float = 30.0, *, remote_stopped=False) -> None:
        self.clear_step_cache()
        if self._closed:
            return
        self._closing = True
        if self._submit_helper is not None:
            # Drain a possibly un-joined submission first: an accepted one is
            # reconciled by the closing reap through ``_submission_owner``.
            self._submit_helper_queue.put(None)
            self._submit_helper.join(timeout=timeout_s)
            self._submit_helper = None
            self._submit_helper_queue = None
        if self._native is not None:
            # The caller must first stop planners, retire tasks and prove that
            # the peer no longer scans IPC. A failed close retains every owner.
            if self._ledger is not None:
                self._native.close(timeout_s=timeout_s, remote_stopped=remote_stopped)
            else:
                self._native.close(timeout_s=timeout_s)
            self.reap()
        self._sessions.clear()
        self._coordinator = None
        self._submission_owner = None
        self._closed = True


# One FIFO orders layers sharing the staging workspace and IPC session.
_WORKER: NativeCopyWorker | None = None
_WORKER_LOCK = threading.Lock()


def get_bg_copy_worker() -> NativeCopyWorker | None:
    """Return the process-wide worker, or None when background copy is off."""
    if not bg_copy_enabled():
        return None
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = NativeCopyWorker()
        return _WORKER


def reap_native_writebacks(*, report_pending: bool = True) -> frozenset[str]:
    """Replay lifecycle-visible results without starting or polling an executor.

    ``report_pending=False`` skips the ledger snapshot behind the returned set,
    for callers that only need the replay.
    """
    worker = _WORKER
    # A completed close proved the native task table empty and replayed every
    # result before setting the flag, so there is nothing left to report. A
    # failed close raises earlier, keeping ``_closed`` false, so its retained
    # owners stay visible here.
    if worker is None:
        return frozenset()
    worker.clear_step_cache()
    if worker._ledger is None or worker._closed:
        return frozenset()
    worker.reap()
    if not report_pending:
        return frozenset()
    return frozenset(worker._ledger.snapshot().pending_request_ids)


def native_ledger_is_bound(ledger) -> bool:
    """Whether this process's worker owns ``ledger`` and must close it."""
    worker = _WORKER
    return worker is not None and worker._ledger is ledger


def close_bg_copy_worker(*, remote_stopped: bool = False) -> None:
    """Close the process-wide worker; the proof of remote stop comes from above.

    A failed close leaves ``_WORKER`` in place: its retained owners are still
    reachable, and a later call with proof can complete the teardown.
    """
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is not None:
            _WORKER.close(remote_stopped=remote_stopped)
            _WORKER = None
