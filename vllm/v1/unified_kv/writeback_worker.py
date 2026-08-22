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
and the per-layer barrier (:meth:`BgCopyWorker.drain`) re-establishes the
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

import queue
import threading
from collections.abc import Callable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_BG_COPY_ENABLED = None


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


# Process-wide singleton: the admission path is per-layer but the staging
# arena and the descriptor session are process-shared, so one FIFO preserves
# the submission order across layers.
_WORKER: BgCopyWorker | None = None
_WORKER_LOCK = threading.Lock()


def get_bg_copy_worker() -> BgCopyWorker | None:
    """Return the process-wide worker, or None when background copy is off."""
    if not bg_copy_enabled():
        return None
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = BgCopyWorker()
        return _WORKER


def close_bg_copy_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is not None:
            _WORKER.close()
            _WORKER = None
