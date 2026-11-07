# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-iteration timeline of the engine core's busy loop.

``VLLM_ENGINE_STEP_TRACE=1`` stamps ``perf_counter_ns`` at fixed points of each
busy-loop iteration (input queue, the scheduler's phases, dispatch,
post-dispatch work, the wait for the oldest in-flight batch, output update and
hand-off) and, every ``VLLM_ENGINE_STEP_TRACE_WINDOW`` iterations (default 400),
prints the mean time between consecutive marks. The turnaround is the time
from one iteration's ``wait`` (the oldest batch's output arrived) to the next
iteration's ``disp`` (the next batch went out): the workers starve when it
exceeds the batches in flight. Its quantiles are printed together with the
interval means and per-iteration counts over the slowest tenth of iterations,
and the breakdown of the slowest iteration. ``span(name)`` blocks add their
time to the iteration's ``[name]`` (and one to its ``n.name`` count), for work
that repeats inside a phase, e.g. per admitted request.
"""

import contextlib
import os
import time

ENABLED = os.environ.get("VLLM_ENGINE_STEP_TRACE", "0") == "1"
_WINDOW = int(os.environ.get("VLLM_ENGINE_STEP_TRACE_WINDOW", "400"))


def _means(rows: list[dict[str, int]], scale: float, per_row: bool = False) -> str:
    """Mean of each key over the rows having it (``(xF)``: share of rows), or
    over all rows with ``per_row``."""
    sums: dict[str, int] = {}
    hits: dict[str, int] = {}
    for row in rows:
        for key, value in row.items():
            sums[key] = sums.get(key, 0) + value
            hits[key] = hits.get(key, 0) + 1
    n = len(rows)
    if per_row:
        return " ".join(f"{key}={sums[key] / n / scale:.3f}" for key in sums)
    return " ".join(
        f"{key}={sums[key] / hits[key] / scale:.3f}"
        f"{'' if hits[key] == n else f'(x{hits[key] / n:.2f})'}"
        for key in sums
    )


class _Trace:
    def __init__(self) -> None:
        self.marks: list[tuple[str, int]] = []
        self.counts: dict[str, int] = {}
        self.spans: dict[str, int] = {}
        self.prev_wait_ns: int | None = None
        self.first_ns = 0
        # (intervals ns, counts, turnaround ns or None) per closed iteration.
        self.iters: list[tuple[dict[str, int], dict[str, int], int | None]] = []

    def begin_iteration(self) -> None:
        now = time.perf_counter_ns()
        if self.marks:
            self._close(now)
        else:
            self.first_ns = now
        self.marks = [("loop", now)]
        self.counts = {}
        self.spans = {}

    def mark(self, name: str) -> None:
        self.marks.append((name, time.perf_counter_ns()))

    def count(self, name: str, value: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + value

    def add(self, name: str, ns: int) -> None:
        self.spans[name] = self.spans.get(name, 0) + ns
        self.count(f"n.{name}")

    def _close(self, now: int) -> None:
        marks = self.marks
        intervals: dict[str, int] = {}
        for (a, ta), (b, tb) in zip(marks, marks[1:]):
            key = f"{a}>{b}"
            intervals[key] = intervals.get(key, 0) + tb - ta
        key = f"{marks[-1][0]}>next"
        intervals[key] = intervals.get(key, 0) + now - marks[-1][1]
        intervals.update((f"[{name}]", ns) for name, ns in self.spans.items())
        last = dict(marks)
        turnaround = None
        if self.prev_wait_ns is not None and "disp" in last:
            turnaround = last["disp"] - self.prev_wait_ns
        self.prev_wait_ns = last.get("wait")
        self.iters.append((intervals, self.counts, turnaround))
        if len(self.iters) == _WINDOW:
            self._report(now)

    def _report(self, now: int) -> None:
        iters, self.iters = self.iters, []
        n = len(iters)
        period = (now - self.first_ns) / n / 1e6
        self.first_ns = now
        turns = sorted(t for _, _, t in iters if t is not None)
        if turns:
            q = [
                turns[min(len(turns) - 1, int(p * len(turns)))] / 1e6
                for p in (0.5, 0.9, 0.99)
            ]
            cut = turns[min(len(turns) - 1, int(0.9 * len(turns)))]
            turn = (
                f"turnaround p50={q[0]:.3f} p90={q[1]:.3f} p99={q[2]:.3f} "
                f"max={turns[-1] / 1e6:.3f}(n={len(turns)})"
            )
        else:
            cut, turn = None, "turnaround n=0"
        slow = [
            it for it in iters if cut is not None and it[2] is not None and it[2] >= cut
        ]
        worst = max(iters, key=lambda it: -1 if it[2] is None else it[2])
        print(
            f"engine-step t={time.strftime('%H:%M:%S')} pid={os.getpid()} n={n} "
            f"period={period:.3f}ms {turn} | {_means([i for i, _, _ in iters], 1e6)} "
            f"| counts {_means([c for _, c, _ in iters], 1.0, per_row=True)} "
            f"| slow {_means([i for i, _, _ in slow], 1e6)} "
            f"| slow counts {_means([c for _, c, _ in slow], 1.0, per_row=True)} "
            f"| worst {_means([worst[0]], 1e6)} "
            f"| worst counts {_means([worst[1]], 1.0, per_row=True)}",
            flush=True,
        )


_trace = _Trace()


def begin_iteration() -> None:
    if ENABLED:
        _trace.begin_iteration()


def mark(name: str) -> None:
    if ENABLED:
        _trace.mark(name)


def count(name: str, value: int = 1) -> None:
    if ENABLED:
        _trace.count(name, value)


class _Span:
    __slots__ = ("name", "start")

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        self.start = time.perf_counter_ns()

    def __exit__(self, *exc) -> None:
        _trace.add(self.name, time.perf_counter_ns() - self.start)


_NULL_SPAN = contextlib.nullcontext()


def span(name: str) -> contextlib.AbstractContextManager:
    return _Span(name) if ENABLED else _NULL_SPAN
