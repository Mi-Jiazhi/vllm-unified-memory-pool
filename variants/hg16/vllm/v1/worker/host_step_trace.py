# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step host timeline of a worker's model thread.

``VLLM_HOST_STEP_TRACE=1`` stamps ``perf_counter_ns`` at fixed points of each
scheduler step (one ``execute_model`` RPC and the ``sample_tokens`` RPC after
it) and, every ``VLLM_HOST_STEP_TRACE_WINDOW`` steps (default 400), prints the
mean time between consecutive marks. Two CUDA events around the forward give
its GPU span and the GPU idle gap before it. The gap counts as host-bound when
the previous forward had already finished by the time the host started
issuing this one, i.e. the GPU was waiting for the host; otherwise it is
dependency-bound (cross-stage receive, token ring, stream waits).
"""

import os
import time
from collections import deque

import torch

ENABLED = os.environ.get("VLLM_HOST_STEP_TRACE", "0") == "1"
_WINDOW = int(os.environ.get("VLLM_HOST_STEP_TRACE_WINDOW", "400"))
# One line per forward (its span and the idle gap before it), in order, so
# forwards can be matched with the engine's steps.
_FORWARDS = os.environ.get("VLLM_HOST_STEP_TRACE_FORWARDS", "0") == "1"


class _Trace:
    def __init__(self) -> None:
        self.marks: list[tuple[str, int]] = []
        self.sums: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        self.steps = 0
        self.first_ns = 0
        self.gpu_pending: deque = deque()
        self.prev_end: torch.cuda.Event | None = None
        self.fwd_begin: tuple | None = None
        self.gpu = dict(n=0, span=0.0, host_gap=0.0, host_n=0, dep_gap=0.0)
        self.free_events: list[torch.cuda.Event] = []
        self.forwards = 0

    def _event(self) -> torch.cuda.Event:
        if self.free_events:
            return self.free_events.pop()
        return torch.cuda.Event(enable_timing=True)

    def mark(self, name: str) -> None:
        self.marks.append((name, time.perf_counter_ns()))

    def begin_step(self) -> None:
        now = time.perf_counter_ns()
        marks = self.marks
        if marks:
            sums, counts = self.sums, self.counts
            prev_name, prev_t = marks[0]
            for name, t in marks[1:]:
                key = f"{prev_name}>{name}"
                sums[key] = sums.get(key, 0) + t - prev_t
                counts[key] = counts.get(key, 0) + 1
                prev_name, prev_t = name, t
            key = f"{prev_name}>next"
            sums[key] = sums.get(key, 0) + now - prev_t
            counts[key] = counts.get(key, 0) + 1
            self.steps += 1
            if self.steps == _WINDOW:
                self._report(now)
        else:
            self.first_ns = now
        self.marks = [("deq.exec", now)]

    def forward_begin(self) -> None:
        start = self._event()
        prev = self.prev_end
        host_bound = prev is not None and prev.query()
        start.record()
        self.fwd_begin = (start, host_bound, time.time())
        self.mark("fwd.begin")

    def forward_end(self) -> None:
        self.mark("fwd.end")
        if self.fwd_begin is None:
            return
        end = self._event()
        end.record()
        start, host_bound, wall = self.fwd_begin
        self.fwd_begin = None
        self.gpu_pending.append((self.prev_end, start, end, host_bound, wall))
        self.prev_end = end
        g = self.gpu
        while len(self.gpu_pending) > 4 and self.gpu_pending[0][2].query():
            # The popped entry's end stays referenced as the next entry's prev_end.
            prev_end, s, e, hb, wall = self.gpu_pending.popleft()
            if prev_end is None:
                self.free_events.append(s)
                continue
            g["n"] += 1
            span = s.elapsed_time(e)
            g["span"] += span
            gap = prev_end.elapsed_time(s)
            self.free_events += (prev_end, s)
            if _FORWARDS:
                self.forwards += 1
                print(
                    f"host-fwd pid={os.getpid()} i={self.forwards} "
                    f"t={wall:.3f} span={span:.1f} gap={gap:.1f} hb={int(hb)}",
                    flush=True,
                )
            if hb:
                g["host_gap"] += gap
                g["host_n"] += 1
            else:
                g["dep_gap"] += gap

    def _report(self, now: int) -> None:
        n = self.steps
        period = (now - self.first_ns) / n / 1e6
        parts = [
            f"{key}={self.sums[key] / self.counts[key] / 1e6:.3f}"
            f"{'' if self.counts[key] == n else f'(x{self.counts[key] / n:.2f})'}"
            for key in self.sums
        ]
        g = self.gpu
        if g["n"] == 0 and not any(key.startswith("fwd.") for key in self.sums):
            # Idle loop iterations: nothing to report, and at their rate the
            # lines would interleave with other workers' log lines.
            self.sums.clear()
            self.counts.clear()
            self.steps = 0
            self.first_ns = now
            return
        m = max(g["n"], 1)
        print(
            f"host-step dev={torch.cuda.current_device()} pid={os.getpid()} n={n} "
            f"period={period:.3f}ms gpu_span={g['span'] / m:.3f} "
            f"gpu_gap_host={g['host_gap'] / m:.3f}(n={g['host_n']}/{g['n']}) "
            f"gpu_gap_dep={g['dep_gap'] / m:.3f} | " + " ".join(parts),
            flush=True,
        )
        self.sums.clear()
        self.counts.clear()
        self.steps = 0
        self.first_ns = now
        g.update(n=0, span=0.0, host_gap=0.0, host_n=0, dep_gap=0.0)


_trace = _Trace()


def begin_step() -> None:
    if ENABLED:
        _trace.begin_step()


def mark(name: str) -> None:
    if ENABLED:
        _trace.mark(name)


def forward_begin() -> None:
    if ENABLED:
        _trace.forward_begin()


def forward_end() -> None:
    if ENABLED:
        _trace.forward_end()
