# SPDX-License-Identifier: Apache-2.0
"""Background worker that runs LServe PK/TMA LRU cache installs off the decode
critical path.

The install (``_maybe_install_pk_lru_pages_from_staging`` in ``lserve.py``) does
CPU-heavy LRU planning/commit plus device-to-device staging copies. Running it
inline between attention kernels starves the decode GPU (sparse utilization).
This worker moves that work to a dedicated daemon thread with its own CUDA
stream, so it overlaps with the current layer's GPU attention.

Synchronization model (pipeline + join-before-next-fetch):

* The install job reads the *live* PK staging buffer on the worker stream and
  copies the fetched pages into local KV blocks.
* The PK staging buffer is a single, reused region that the prefill producer
  overwrites on the next fetch. Before that next fetch runs, the main thread
  calls :meth:`drain` to join the pending install (its CPU commit and its
  worker-stream copies out of staging both complete first). This restores the
  ordering that a single compute stream used to provide for free.

All LRU host-state mutations (plan/commit/clear) are funneled through this single
worker thread, so the non-thread-safe C++ LRU state is never touched
concurrently. ``submit_lru_clear`` keeps request-teardown clears ordered behind
any pending installs for the same request.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


class LruInstallWorker:
    """Daemon thread that runs LRU cache installs on its own CUDA stream."""

    def __init__(self) -> None:
        self._device: torch.device | None = None
        self._stream: torch.cuda.Stream | None = None

        self._queue: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()

        self._thread = threading.Thread(
            target=self._loop,
            name="lserve-lru-install",
            daemon=True,
        )
        self._thread.start()

    def _ensure_device(self, device: torch.device) -> None:
        if self._device is None:
            self._device = device
            with torch.cuda.device(device):
                self._stream = torch.cuda.Stream(device=device)

    def raise_if_error(self) -> None:
        """Re-raise (once) any exception a worker job hit, on the caller thread."""
        with self._error_lock:
            exc = self._error
            self._error = None
        if exc is not None:
            raise RuntimeError("LServe async LRU install worker failed") from exc

    # -- main-thread entry points ------------------------------------------

    def submit(
        self,
        device: torch.device,
        job: Callable[[], None],
        wait_event: "torch.cuda.Event | None" = None,
    ) -> None:
        """Enqueue an install ``job`` to run on the worker thread/stream.

        ``job`` reads the live staging buffer, so the caller MUST :meth:`drain`
        before the next fetch overwrites staging. ``wait_event`` (optional) is a
        CUDA event recorded on the decode stream after the PK fetch; the worker
        stream waits on it before running ``job`` so the copy reads fetched
        staging without any host-side sync (used by the NOSYNC path).
        """
        self.raise_if_error()
        self._ensure_device(device)
        self._queue.put((job, wait_event))

    def submit_lru_clear(self, clear_fn: Callable[[], None]) -> None:
        """Enqueue a request-teardown LRU clear, ordered behind pending installs."""
        self.raise_if_error()
        self._queue.put((clear_fn, None))

    def drain(self) -> None:
        """Block until all queued jobs finish, then surface any error.

        Call this before the next PK fetch overwrites the staging buffer.
        """
        self._queue.join()
        self.raise_if_error()

    # -- worker thread ------------------------------------------------------

    def _loop(self) -> None:
        # Bind this dedicated worker thread's current device+stream ONCE (below,
        # on the first job). The per-job ``with torch.cuda.stream(stream)`` context
        # manager was ~30-38us of GIL-held torch.cuda Python every install
        # (device-index resolution, is_available checks, current_stream
        # save/restore) -- pure GIL contention that stalled the decode main
        # thread. This thread only ever runs install jobs, so its current stream
        # can stay the worker stream permanently; no per-job save/restore needed.
        stream_bound = False
        while True:
            item = self._queue.get()
            if item is None:  # shutdown sentinel
                self._queue.task_done()
                break
            job, wait_event = item
            try:
                stream = self._stream
                if stream is not None:
                    if not stream_bound:
                        torch.cuda.set_device(stream.device)
                        torch.cuda.set_stream(stream)
                        stream_bound = True
                    # NOSYNC ordering: wait (on the worker stream, GPU-side)
                    # for the decode-stream fetch to complete before reading
                    # the live staging buffer.
                    if wait_event is not None:
                        stream.wait_event(wait_event)
                    job()
                    # Ensure worker-stream copies out of staging have completed
                    # before drain() lets the caller overwrite staging.
                    stream.synchronize()
                else:
                    job()
            except BaseException as exc:  # noqa: BLE001 - surfaced to main thread
                with self._error_lock:
                    if self._error is None:
                        self._error = exc
                logger.exception("LServe async LRU install job failed")
            finally:
                self._queue.task_done()

    def shutdown(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_LRU_INSTALL_WORKER: LruInstallWorker | None = None
_LRU_INSTALL_WORKER_LOCK = threading.Lock()


def get_lru_install_worker() -> LruInstallWorker:
    """Return the process-wide LRU install worker, creating it on first use."""
    global _LRU_INSTALL_WORKER
    if _LRU_INSTALL_WORKER is None:
        with _LRU_INSTALL_WORKER_LOCK:
            if _LRU_INSTALL_WORKER is None:
                _LRU_INSTALL_WORKER = LruInstallWorker()
    return _LRU_INSTALL_WORKER


def has_lru_install_worker() -> bool:
    return _LRU_INSTALL_WORKER is not None


def drain_lru_install_worker() -> None:
    """Join any pending install jobs (before staging reuse, metrics, teardown)."""
    if _LRU_INSTALL_WORKER is not None:
        _LRU_INSTALL_WORKER.drain()


def submit_or_run_lru_clear(clear_fn: Callable[[], None]) -> None:
    """Run an LRU request-teardown clear, ordered behind pending installs.

    If the background worker exists, the clear is enqueued so it stays ordered
    after any installs already queued for the same request (the C++ LRU state is
    not thread-safe). Otherwise (synchronous mode, or no install has run yet)
    the clear runs inline.
    """
    if _LRU_INSTALL_WORKER is not None:
        _LRU_INSTALL_WORKER.submit_lru_clear(clear_fn)
    else:
        clear_fn()
