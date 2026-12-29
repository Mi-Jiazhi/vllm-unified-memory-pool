# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Overlapped remote fetch: side-stream `fire`, main-stream compute, then join.

The fused `fire_and_wait` entry point spin-polls on the caller's stream, so the
transfer latency is fully exposed: nothing queued behind it can run while the
pages are in flight. This module drives the split `fire`/`wait` pair instead:

    fire on side stream  ->  local partial attention on main stream
                         ->  main stream waits on a side-stream event
                         ->  remote partial attention

Two rules keep the overlap real, and both are easy to lose by accident:

* The side stream must observe everything the main stream has already queued
  (the miss-detection kernels write the request buffer that `fire` signals on),
  so the side stream waits on a main-stream event before `fire`.
* No host synchronization may happen between fire and join. A synchronous
  status read -- the fused path's `get_fetch_status` uses a blocking
  `cudaMemcpy` -- drains the stream and erases the overlap. Status is therefore
  copied asynchronously into a pinned buffer and read one step later.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# FetchStatus.error_code values, mirroring the CUDA struct.
FETCH_OK = 0
FETCH_TIMEOUT = 1
FETCH_OVERFLOW = 2

_ERROR_NAMES = {
    FETCH_OK: "OK",
    FETCH_TIMEOUT: "TIMEOUT",
    FETCH_OVERFLOW: "OVERFLOW",
}


@dataclass(frozen=True)
class FetchOutcome:
    """Decoded FetchStatus, read from the pinned buffer after the event fires."""

    error_code: int
    last_completed_tag: int
    miss_count: int
    poll_iters: int

    @property
    def ok(self) -> bool:
        return self.error_code == FETCH_OK

    def raise_for_error(self, request_tag: int) -> None:
        if self.ok:
            return
        name = _ERROR_NAMES.get(self.error_code, "UNKNOWN")
        raise RuntimeError(
            f"Unified KV remote fetch failed: error_code={self.error_code} "
            f"({name}), request_tag={request_tag}, "
            f"last_completed_tag={self.last_completed_tag}, "
            f"miss_count={self.miss_count}."
        )


class OverlappedFetcher:
    """Drives fire/wait on a dedicated side stream with event-based joins.

    One instance per worker. Not thread-safe: DeepSeek layers execute
    sequentially, so a single in-flight fetch per instance is sufficient.
    """

    def __init__(self, ext, device: torch.device, *, timeout_iters: int = 10_000_000):
        self._ext = ext
        self._device = device
        self._timeout_iters = timeout_iters
        # Lower priority than the compute stream would delay the fetch, and the
        # point is to finish it before the local pass ends, so keep the default.
        self._side_stream = torch.cuda.Stream(device=device)
        # Events are reused; recording again is cheap and avoids per-layer
        # allocation in the decode hot path.
        self._main_ready = torch.cuda.Event()
        self._fetch_done = torch.cuda.Event()
        # Pinned staging for the async status copy. Reading device memory
        # synchronously inside a layer would defeat the overlap.
        self._status_host = torch.empty(
            ext.fetch_status_bytes(), dtype=torch.uint8, device="cpu"
        ).pin_memory()
        self._pending_tag: int | None = None
        # An un-recorded (or previously completed) CUDA event reports
        # query() == True, so the event alone cannot tell us whether *this*
        # fetch's status copy has landed. Track the join explicitly.
        self._status_pending = False

    @property
    def side_stream(self) -> torch.cuda.Stream:
        return self._side_stream

    def fire(self, request_tag: int) -> None:
        """Signal the producer on the side stream and return immediately.

        Must be called *after* the miss-detection kernels are queued on the main
        stream and *before* the local pass, otherwise the structure degenerates
        to the serial order it replaces.
        """
        main = torch.cuda.current_stream(self._device)
        # The side stream must not signal before the request buffer written by
        # the main stream's detect kernels is visible.
        self._main_ready.record(main)
        self._side_stream.wait_event(self._main_ready)
        with torch.cuda.stream(self._side_stream):
            self._ext.launch_fire(request_tag, self._side_stream.cuda_stream)
        self._pending_tag = request_tag
        self._status_pending = False

    def join(self, request_tag: int) -> None:
        """Block the main stream (not the host) until the fetch has landed."""
        if self._pending_tag != request_tag:
            raise RuntimeError(
                f"join(request_tag={request_tag}) does not match the in-flight "
                f"fetch {self._pending_tag}; fire/join must be paired."
            )
        with torch.cuda.stream(self._side_stream):
            self._ext.launch_wait(
                request_tag, self._timeout_iters, self._side_stream.cuda_stream
            )
            # Queue the status copy behind wait on the same stream, so the
            # pinned buffer is only written once the poll has resolved.
            self._ext.copy_fetch_status_async(
                self._status_host.data_ptr(), self._side_stream.cuda_stream
            )
        self._fetch_done.record(self._side_stream)
        self._status_pending = True
        # Ordering only: the main stream may not read staging until the transfer
        # is complete. This does not stall the host.
        torch.cuda.current_stream(self._device).wait_event(self._fetch_done)

    def poll_outcome(self) -> FetchOutcome | None:
        """Return the last fetch's status if its copy has completed.

        Returns None while the copy is still in flight (or before join), so
        callers can check errors on a later step without ever forcing a
        synchronization.
        """
        if not self._status_pending or not self._fetch_done.query():
            return None
        return self._consume_status()

    def outcome_blocking(self) -> FetchOutcome:
        """Synchronize the side stream and decode the status.

        Only for tests and error paths. Never call this inside a layer.
        """
        self._side_stream.synchronize()
        return self._consume_status()

    def _consume_status(self) -> FetchOutcome:
        # int32 fields in declaration order: error_code, last_completed_tag,
        # miss_count, poll_iters (see struct FetchStatus).
        head = self._status_host[:16].view(torch.int32).tolist()
        self._pending_tag = None
        self._status_pending = False
        return FetchOutcome(
            error_code=head[0],
            last_completed_tag=head[1],
            miss_count=head[2],
            poll_iters=head[3],
        )
