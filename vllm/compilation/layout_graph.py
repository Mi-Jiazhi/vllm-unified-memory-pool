# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of short eager launch sequences, keyed by input layout.

Eager segments of a breakable CUDA graph replay (attention regions that must
run host code) still launch fixed kernel sequences whose inputs live at stable
addresses: graph-pool activations, persistent caches and workspaces. Replaying
such a sequence as a CUDA graph removes its per-launch Python overhead (Triton
launches cost tens of microseconds each).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_UNSEEN = object()


def tensor_layout(tensors: tuple[torch.Tensor, ...], scalars: tuple) -> tuple:
    """Everything a captured launch sequence bakes in about its inputs."""
    return scalars + tuple(
        [(t.data_ptr(), t.dtype, t.shape, t.stride()) for t in tensors]
    )


class LayoutGraphCache:
    """Per-call-site CUDA graphs of a launch sequence, keyed by input layout.

    A layout seen twice is captured and replayed from then on; the first
    sighting runs eagerly so every Triton kernel is compiled and autotuned
    before capture. The callable must read its inputs only through the tensors
    in the layout (plus the scalars), and must not keep tensors it allocates.
    Capture is thread-local, so other threads may keep issuing CUDA work.
    Least recently used layouts are evicted beyond ``max_layouts``.

    With ``keep_graphs`` each graph keeps its ``cudaGraph_t`` after
    instantiation, so a ``before_replay`` callback can update kernel node
    parameters of the instantiated graph before every replay.
    """

    _pool = None
    _retired: list[torch.cuda.CUDAGraph] = []
    # cuBLAS keeps a workspace per (handle, stream) for the life of the
    # process, so every capture shares one stream per device.
    _streams: dict[int, torch.cuda.Stream] = {}

    def __init__(
        self,
        name: str,
        max_layouts: int = 24,
        enabled: bool = True,
        keep_graphs: bool = False,
    ):
        self.name = name
        self.max_layouts = int(
            os.environ.get("VLLM_LAYOUT_GRAPH_MAX_LAYOUTS", str(max_layouts))
        )
        self.enabled = (
            enabled and os.environ.get("VLLM_DISABLE_LAYOUT_GRAPH", "0") != "1"
        )
        self.keep_graphs = keep_graphs
        self.graphs: OrderedDict[tuple, torch.cuda.CUDAGraph | None] = OrderedDict()
        self._last_hit: tuple[tuple, torch.cuda.CUDAGraph] | None = None

    def run(
        self,
        fn: Callable[[], object],
        tensors: tuple[torch.Tensor, ...],
        scalars: tuple = (),
        before_replay: Callable[[torch.cuda.CUDAGraph], None] | None = None,
    ) -> None:
        if not self.enabled:
            fn()
            return
        key = tensor_layout(tensors, scalars)
        last = self._last_hit
        if last is not None and last[0] == key:
            graph = last[1]
            if before_replay is not None:
                before_replay(graph)
            graph.replay()
            return
        graph = self.graphs.get(key, _UNSEEN)
        if graph is not _UNSEEN:
            if len(self.graphs) > 1:
                self.graphs.move_to_end(key)
            if graph is None:
                graph = self._capture(fn, key)
                if graph is None:
                    return
            self._last_hit = (key, graph)
            if before_replay is not None:
                before_replay(graph)
            graph.replay()
            return
        self.graphs[key] = None
        if len(self.graphs) > self.max_layouts:
            evicted_key, evicted = self.graphs.popitem(last=False)
            if last is not None and last[0] == evicted_key:
                self._last_hit = None
            if evicted is not None:
                type(self)._retired.append(evicted)
        fn()

    def _capture(
        self, fn: Callable[[], object], key: tuple
    ) -> torch.cuda.CUDAGraph | None:
        cls = type(self)
        current = torch.cuda.current_stream()
        stream = cls._streams.get(current.device_index)
        if stream is None:
            stream = cls._streams[current.device_index] = torch.cuda.Stream()
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph(keep_graph=self.keep_graphs)
        from vllm.v1.unified_kv.worker_placement import (
            drain_pending_writeback_submit,
        )

        # thread_local capture fails the writeback helper's own CUDA calls
        # while it is active; join any in-flight submission first.
        drain_pending_writeback_submit()
        begun = False
        try:
            with torch.cuda.stream(stream):
                if cls._pool is None:
                    cls._pool = torch.cuda.graph_pool_handle()
                graph.capture_begin(
                    pool=cls._pool, capture_error_mode="thread_local"
                )
                begun = True
                try:
                    fn()
                finally:
                    if begun:
                        graph.capture_end()
        except Exception:
            logger.warning(
                "Layout graph capture failed for %s; keeping it eager.",
                self.name,
                exc_info=True,
            )
            self.enabled = False
            for g in self.graphs.values():
                if g is not None:
                    cls._retired.append(g)
            self.graphs.clear()
            current.wait_stream(stream)
            fn()
            return None
        current.wait_stream(stream)
        if self.keep_graphs:
            graph.instantiate()
        self.graphs[key] = graph
        return graph
