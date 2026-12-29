# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Background executor for Unified KV block-table patches.

Applying an admission round's remaps to the batch block table (Python row
mirror, numpy persistent table, and one small H2D write per request) is pure
host-side bookkeeping, so like the LRU plan/commit it does not need the main
forward thread. Each patch callable is handed to one daemon thread; the main
thread re-establishes ordering with :func:`flush_patches` at the points where
the forward pass next reads the patched state: before each layer's miss
detect, before the admission submit snapshots block rows, and at the end of
the step, before the scheduler can finish requests and condense the batch.

The worker issues its GPU writes on the stream captured at submit time (the
main forward stream), so a flushed patch is stream-ordered ahead of every
kernel the main thread enqueues afterwards, exactly as an inline patch would
be. Set ``UNIFIED_KV_ASYNC_BT_PATCH=0`` to run patches inline.
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable

import torch


class _BlockTablePatchWorker:
    """Single-threaded executor; ``flush`` is the ordering barrier."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._pending = 0
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._stream: torch.cuda.Stream | None = None

    def submit(self, fn: Callable[[], None]) -> None:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="ukv-bt-patch", daemon=True
                )
                self._thread.start()
            self._pending += 1
        if self._stream is None and torch.cuda.is_initialized():
            self._stream = torch.cuda.current_stream()
        self._queue.put(fn)

    def flush(self) -> None:
        with self._idle:
            while self._pending > 0:
                self._idle.wait()
        with self._lock:
            error, self._error = self._error, None
        if error is not None:
            raise error

    def _run(self) -> None:
        while True:
            fn = self._queue.get()
            stream = self._stream
            try:
                if stream is not None:
                    with torch.cuda.stream(stream):
                        fn()
                else:
                    fn()
            except BaseException as error:
                with self._lock:
                    if self._error is None:
                        self._error = error
            finally:
                with self._lock:
                    self._pending -= 1
                    if self._pending == 0:
                        self._idle.notify_all()


_WORKER: _BlockTablePatchWorker | None = None


def submit_patch(fn: Callable[[], None]) -> None:
    """Run ``fn`` on the patch worker, or inline when the worker is disabled."""
    global _WORKER
    if os.environ.get("UNIFIED_KV_ASYNC_BT_PATCH", "1") == "0":
        fn()
        return
    if _WORKER is None:
        _WORKER = _BlockTablePatchWorker()
    _WORKER.submit(fn)


def flush_patches() -> None:
    """Block until every submitted patch has finished; reraise its first error."""
    worker = _WORKER
    if worker is not None:
        worker.flush()
