# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Lazy CUDA-graph capture for pure eager segments.

The DeepSeek V4 attention path runs several kernel clusters eagerly between
piecewise graph pieces (they share a region with unified-KV side effects that
must stay out of graphs). The clusters themselves are pure device work with
bucket-static shapes, so their per-launch host cost (triton JIT dispatch,
FP8 GEMM wrapper overhead) is pure waste on the host-bound decode path.

This helper captures such a segment once, at its first sighting *during the
model's own graph-capture phase*, and replays it afterwards:

* capture only happens while ``vllm.compilation.monitor``'s capture phase is
  active. Live decode steps in this system carry long-lived concurrent device
  work (peer-fetch spin kernels, the admission worker's stream), and any
  device-wide synchronization — including the one a caching-allocator reclaim
  or a fresh ``cudaMalloc`` can trigger — can deadlock against it. Entries
  are therefore created exclusively during the capture phase; a bucket first
  seen during live serving runs eagerly forever;
* callers declare which inputs are unstable (fresh GEMM outputs): those are
  staged through persistent buffers allocated at capture time, one small D2D
  copy per input per call. No allocation ever happens on the replay path;
* stable inputs (persistent runner/module buffers) are not copied, but their
  address is verified on every call — a moved buffer falls back to eager
  execution instead of silently reading stale memory;
* capture uses ``thread_local`` error mode so an unrelated background thread
  cannot abort it, and drives ``capture_begin``/``capture_end`` directly:
  ``torch.cuda.graph``'s context manager device-synchronizes on entry, which
  is unsafe here for the reason above;
* any capture failure permanently falls back to eager for that key.

Set ``VLLM_DSV4_EAGER_SEGMENT_GRAPH=0`` to disable (pure eager execution).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from vllm.forward_context import is_forward_context_available
from vllm.logger import init_logger

try:  # Hoisted to module level: a per-call import costs ~2us on the hot path.
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
    )
except ImportError:
    BreakableCUDAGraphCapture = None

logger = init_logger(__name__)


def _breakable_capture_window():
    """The active breakable-capture context, or None.

    Non-None with ``_capturing == False`` means we are inside an eager-break
    window of the startup graph capture: the only phase where allocating
    graph pools and staging buffers is safe (no concurrent fetch/admission
    device work exists yet). During live replay the context is None.
    """
    if BreakableCUDAGraphCapture is None:
        return None
    return BreakableCUDAGraphCapture.current()


def _capture_phase_active() -> bool:
    # The startup graph capture runs eager-break windows with the breakable
    # context alive but momentarily not capturing. Live replay runs with no
    # context at all, and profile/dummy runs likewise — so this is exactly
    # "the startup capture phase", the only time allocation is safe.
    capture = _breakable_capture_window()
    if capture is not None:
        return not capture._capturing
    # torch.compile piecewise capture blocks set the monitor flag without a
    # breakable context.
    from vllm.compilation import monitor

    return monitor.cudagraph_capturing_enabled


def eager_segment_graph_enabled() -> bool:
    return os.environ.get("VLLM_DSV4_EAGER_SEGMENT_GRAPH", "1") == "1"


_MAX_CAPTURE_TOKENS = int(
    os.environ.get("VLLM_DSV4_EAGER_SEGMENT_GRAPH_MAX_TOKENS", "256")
)


def _max_capture_tokens() -> int:
    # Decode-side buckets are tiny; large buckets belong to prefill-heavy
    # steps where launch overhead amortizes and graph memory does not.
    # Latched at import: the env var is a startup knob, and re-reading it
    # per call costs host time on the decode hot path.
    return _MAX_CAPTURE_TOKENS


# Staging buffers are shared across every callsite/layer: replays are
# strictly sequential within a step, so one buffer per (shape, dtype, device)
# suffices and per-layer copies would waste hundreds of MiB.
_STAGING: dict[tuple[Any, ...], torch.Tensor] = {}


def _staging_for(t: torch.Tensor, scope: Any = None) -> torch.Tensor:
    # The scope disambiguates same-shape staged inputs: two staged tensors
    # with identical shape/dtype (e.g. local_out and remote_out of the split
    # merge) must NOT share a buffer, or the later copy overwrites the
    # earlier one's content before the replay reads it. Only capture-sized
    # buckets ever allocate, so per-(graph, input) buffers stay small.
    key = (scope, tuple(t.shape), t.dtype, t.device)
    buf = _STAGING.get(key)
    if buf is None:
        buf = torch.empty_like(t)
        _STAGING[key] = buf
    return buf


class _Entry:
    __slots__ = (
        "state",
        "stable",
        "static_inputs",
        "stable_ptrs",
        "has_staged",
        "graph",
        "static_outputs",
        "mismatches",
    )

    def __init__(self) -> None:
        # captured: replaying; failed/eager: always eager.
        self.state = "captured"
        self.stable: list[bool] = []
        self.static_inputs: list[torch.Tensor] = []
        # Capture-time addresses of the static inputs and whether any input
        # needs a staging copy: the all-stable replay loop compares against
        # the frozen pointers instead of re-calling data_ptr on both sides.
        self.stable_ptrs: list[int] = []
        self.has_staged = False
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_outputs: Any = None
        self.mismatches = 0


class EagerSegmentGraph:
    """Capture/replay cache for one eager callsite.

    ``fn`` receives the (possibly staged) input tensors positionally and must
    be a pure function of its tensor arguments plus persistent module state:
    no host reads of device values, no data-dependent shapes. ``staged``
    marks which inputs are fresh per-call allocations needing a staging copy;
    the rest must be persistent buffers and are address-verified per call.
    """

    # Bound on distinct shape buckets captured per callsite; beyond this the
    # segment stays eager (avoids unbounded graph memory on erratic shapes).
    MAX_ENTRIES = 32

    def has_entry(self, key: Any) -> bool:
        return key in self._entries

    def capture_entry(
        self,
        key: Any,
        inputs: list[torch.Tensor],
        fn: Callable[..., Any],
        staged: list[bool],
    ) -> Any:
        """Eagerly run ``fn`` once, then unconditionally capture it for ``key``.

        Unlike :meth:`run`, which only creates entries during the model's
        graph-capture phase, this is for explicit warmup callsites that
        already know they are in a safe window (startup, before any
        fetch/admission background device work exists). Returns the eager
        result of this call; on capture failure the entry is marked failed
        and later :meth:`run` calls fall back to eager.
        """
        entry = _Entry()
        entry.stable = [not flag for flag in staged]
        entry.has_staged = not all(entry.stable)
        entry.static_inputs = [
            live if is_stable else _staging_for(live, (self.name, idx))
            for idx, (live, is_stable) in enumerate(
                zip(inputs, entry.stable, strict=True)
            )
        ]
        entry.stable_ptrs = [t.data_ptr() for t in entry.static_inputs]
        result = fn(*inputs)
        try:
            self._capture(entry, inputs, fn)
        except Exception:
            logger.warning(
                "EagerSegmentGraph %s: warmup capture failed for key %r; "
                "falling back to eager",
                self.name,
                key,
                exc_info=True,
            )
            entry.state = "failed"
            entry.graph = None
        self._entries[key] = entry
        return result

    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: dict[Any, _Entry] = {}
        self._debug_seen: set[Any] = set()
        # One pool per callsite, shared by its bucket graphs: per-entry
        # private pools reserve an arena each and the layer×bucket aggregate
        # exhausts the decode capture budget, while the platform-global pool
        # asserts on capture_begin once any graph that used it was freed.
        self._pool = None

    def run(
        self,
        key: Any,
        inputs: list[torch.Tensor],
        fn: Callable[..., Any],
        staged: list[bool],
    ) -> Any:
        capture = _breakable_capture_window()
        breakable_capturing = capture is not None and capture._capturing
        if (
            not eager_segment_graph_enabled()
            or not is_forward_context_available()
            or torch.cuda.is_current_stream_capturing()
            or breakable_capturing
        ):
            if (
                os.environ.get("VLLM_DSV4_EAGER_SEGMENT_GRAPH_DEBUG") == "1"
                and key not in self._debug_seen
            ):
                self._debug_seen.add(key)
                logger.info(
                    "EagerSegmentGraph %s: key %r gated (enabled=%s, "
                    "stream_capturing=%s, breakable=%s)",
                    self.name,
                    key,
                    eager_segment_graph_enabled(),
                    torch.cuda.is_current_stream_capturing(),
                    breakable_capturing,
                )
            return fn(*inputs)

        entry = self._entries.get(key)
        if entry is None:
            if (
                len(self._entries) >= self.MAX_ENTRIES
                or inputs[0].shape[0] > _max_capture_tokens()
                or not _capture_phase_active()
            ):
                # Buckets first seen during live serving stay eager: creating
                # an entry would allocate device memory mid-step, and any
                # allocation can device-synchronize against the fetch/admission
                # machinery. Oversized buckets stay eager as well: they are
                # prefill-heavy steps where launch overhead amortizes.
                if os.environ.get("VLLM_DSV4_EAGER_SEGMENT_GRAPH_DEBUG") == "1":
                    logger.info(
                        "EagerSegmentGraph %s: key %r stays eager "
                        "(entries=%d, capture_phase=%s)",
                        self.name,
                        key,
                        len(self._entries),
                        _capture_phase_active(),
                    )
                return fn(*inputs)
            entry = _Entry()
            entry.stable = [not flag for flag in staged]
            entry.has_staged = not all(entry.stable)
            entry.static_inputs = [
                live if is_stable else _staging_for(live, (self.name, idx))
                for idx, (live, is_stable) in enumerate(
                    zip(inputs, entry.stable, strict=True)
                )
            ]
            entry.stable_ptrs = [t.data_ptr() for t in entry.static_inputs]
            # Run this call eagerly (also warms the JIT), then capture for
            # future calls. Capture records but does not execute, so the
            # eager result is returned for this call.
            result = fn(*inputs)
            try:
                self._capture(entry, inputs, fn)
            except Exception:
                logger.warning(
                    "EagerSegmentGraph %s: capture failed for key %r; "
                    "falling back to eager",
                    self.name,
                    key,
                    exc_info=True,
                )
                entry.state = "failed"
                entry.graph = None
                self._entries[key] = entry
                return result
            self._entries[key] = entry
            return result

        if entry.state != "captured":
            return fn(*inputs)

        # Replay path: stage unstable inputs, verify stable ones still live
        # at their captured addresses. No allocation happens here.
        result, _ = self._replay(entry, key, inputs, fn)
        return result

    def replay_entry(
        self,
        key: Any,
        inputs: list[torch.Tensor],
        fn: Callable[..., Any],
    ) -> tuple[Any, bool]:
        """Replay the pre-captured graph for ``key``; run ``fn`` eagerly otherwise.

        Never captures: entries come from :meth:`capture_entry` during
        explicit warmup, so this is safe to call outside the model's
        capture phase and without a forward context. Returns
        ``(result, replayed)`` so the caller knows whether in-graph side
        effects (e.g. a D2H copy) actually happened.
        """
        if not eager_segment_graph_enabled():
            return fn(*inputs), False
        entry = self._entries.get(key)
        if entry is None or entry.state != "captured":
            return fn(*inputs), False
        if torch.cuda.is_current_stream_capturing():
            return fn(*inputs), False
        return self._replay(entry, key, inputs, fn)

    def static_output_for(self, key: Any) -> Any:
        """The captured graph's static output buffer, or None if unavailable."""
        entry = self._entries.get(key)
        if entry is None or entry.state != "captured":
            return None
        return entry.static_outputs

    def _replay(
        self,
        entry: _Entry,
        key: Any,
        inputs: list[torch.Tensor],
        fn: Callable[..., Any],
    ) -> tuple[Any, bool]:
        assert entry.graph is not None
        if entry.has_staged:
            for idx, (live, staged_input, is_stable) in enumerate(
                zip(inputs, entry.static_inputs, entry.stable, strict=True)
            ):
                if is_stable:
                    if live.data_ptr() != staged_input.data_ptr():
                        if self._stable_input_moved(entry, key, idx, live):
                            return fn(*inputs), False
                else:
                    staged_input.copy_(live, non_blocking=True)
        else:
            # All-stable segment (the fused split graph): compare against the
            # pointers frozen at capture; one data_ptr call per input.
            idx = 0
            for live, ptr in zip(inputs, entry.stable_ptrs):
                if live.data_ptr() != ptr:
                    if self._stable_input_moved(entry, key, idx, live):
                        return fn(*inputs), False
                idx += 1
        entry.graph.replay()
        return entry.static_outputs, True

    def _stable_input_moved(
        self,
        entry: _Entry,
        key: Any,
        idx: int,
        live: torch.Tensor,
    ) -> bool:
        """Record a moved stable input; True when the caller must run eager."""
        entry.mismatches += 1
        logger.warning(
            "EagerSegmentGraph %s: key %r input #%d moved "
            "(capture=%#x, live=%#x, shape=%s)",
            self.name,
            key,
            idx,
            entry.static_inputs[idx].data_ptr(),
            live.data_ptr(),
            tuple(live.shape),
        )
        if entry.mismatches > 2:
            entry.state = "failed"
            logger.warning(
                "EagerSegmentGraph %s: input buffer for key %r keeps moving; "
                "disabling graph",
                self.name,
                key,
            )
        return True

    def _capture(
        self,
        entry: _Entry,
        inputs: list[torch.Tensor],
        fn: Callable[..., Any],
    ) -> None:
        # Stage real data so any data-dependent read baked into the graph
        # sees valid (if not necessarily meaningful) contents.
        for live, staged_input, is_stable in zip(
            inputs, entry.static_inputs, entry.stable, strict=True
        ):
            if not is_stable:
                staged_input.copy_(live)
        # No synchronization anywhere (see module docstring); capture on a
        # side stream only when the caller's stream is the default stream,
        # which cannot capture.
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream() if current.cuda_stream == 0 else current
        graph = torch.cuda.CUDAGraph()
        begun = False
        with torch.cuda.stream(stream):
            try:
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph.capture_begin(
                    pool=self._pool,
                    capture_error_mode="thread_local",
                )
                begun = True
                entry.static_outputs = fn(*entry.static_inputs)
                graph.capture_end()
            except Exception:
                if begun:
                    graph.capture_end()
                raise
        entry.graph = graph
