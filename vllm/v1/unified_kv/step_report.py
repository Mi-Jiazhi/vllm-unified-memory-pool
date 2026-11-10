# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finish a step's device-dependent connector report off the model thread.

``UNIFIED_KV_ASYNC_STEP_REPORT=1``: a producer step's warm candidates and C4A
permutation need the step's forward to have finished. A background thread
waits for it and finishes them, and the worker's output thread sends the
step's reply only once they are done, so the model thread launches the next
step meanwhile. The engine aggregates every rank's reply for a step before it
reads the step, so the report reaches the scheduler exactly as before.
"""

import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

ENABLED = os.environ.get("UNIFIED_KV_ASYNC_STEP_REPORT") == "1"

_active = False
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()
_streams: dict[int, torch.cuda.Stream] = {}


def activate() -> None:
    """Called by a worker whose replies go through an output thread."""
    global _active
    if not ENABLED:
        return
    from vllm.v1.unified_kv.staging_provider import _fault_check_debug_enabled

    # The debug fault consensus runs on the TP CPU group from the model
    # thread, which the report thread's permutation gather also uses.
    _active = not _fault_check_debug_enabled()
    switch_us = os.environ.get("UNIFIED_KV_ASYNC_STEP_REPORT_SWITCH_US")
    if _active and switch_us:
        # The model thread drops the GIL on every kernel launch; a shorter
        # interval bounds how long it then waits for the report thread.
        sys.setswitchinterval(float(switch_us) / 1e6)


def active() -> bool:
    return _active


class DeferredWorkerMeta:
    """Connector worker metadata that a background thread is finishing."""

    def __init__(self, future: Future) -> None:
        self._future = future

    def result(self) -> Any:
        if not self._future.done():
            run_inline_pending()
        return self._future.result()


_inline: list[tuple[Future, Callable[..., Any], tuple[Any, ...]]] = []
_inline_lock = threading.Lock()


def defer_inline(fn: Callable[..., Any], *args: Any) -> DeferredWorkerMeta:
    """Run ``fn`` later on the model thread, at ``run_inline_pending``.

    For the last stage: its model thread waits for the step's sampled tokens
    anyway, so the work runs there once the sampler and drafter are queued,
    overlapping them instead of delaying their launch.
    """
    future: Future = Future()
    with _inline_lock:
        _inline.append((future, fn, args))
    return DeferredWorkerMeta(future)


def run_inline_pending() -> None:
    """Run the deferred inline work on the report stream, in order."""
    with _inline_lock:
        pending = list(_inline)
        _inline.clear()
    for future, fn, args in pending:
        try:
            with torch.cuda.stream(side_stream()):
                future.set_result(fn(*args))
        except Exception as e:
            future.set_exception(e)


def side_stream() -> torch.cuda.Stream:
    """This device's stream for report work, never the model's stream."""
    device = torch.cuda.current_device()
    stream = _streams.get(device)
    if stream is None:
        stream = _streams[device] = torch.cuda.Stream(device=device)
    return stream


def submit(fn: Callable[..., Any], *args: Any) -> DeferredWorkerMeta:
    """Run ``fn`` on this process's report thread, in submission order.

    One thread keeps every rank's per-step collectives in step order.
    """
    global _executor
    device = torch.cuda.current_device()
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(1, thread_name_prefix="ukv-step-report")

    def run() -> Any:
        torch.cuda.set_device(device)
        with torch.cuda.stream(side_stream()):
            return fn(*args)

    return DeferredWorkerMeta(_executor.submit(run))


def resolve(meta: Any) -> Any:
    """Wait for any deferred part of ``meta``."""
    if isinstance(meta, DeferredWorkerMeta):
        return meta.result()
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorWorkerMetadata,
    )

    if isinstance(meta, MultiKVConnectorWorkerMetadata) and any(
        isinstance(m, (DeferredWorkerMeta, MultiKVConnectorWorkerMetadata))
        for m in meta.metadata
    ):
        return MultiKVConnectorWorkerMetadata(
            metadata=tuple(resolve(m) for m in meta.metadata)
        )
    return meta


def resolve_output(output: Any) -> Any:
    """Finish a worker reply's deferred connector report in place."""
    kv_output = getattr(output, "kv_connector_output", None)
    if kv_output is not None and kv_output.kv_connector_worker_meta is not None:
        kv_output.kv_connector_worker_meta = resolve(kv_output.kv_connector_worker_meta)
    return output
