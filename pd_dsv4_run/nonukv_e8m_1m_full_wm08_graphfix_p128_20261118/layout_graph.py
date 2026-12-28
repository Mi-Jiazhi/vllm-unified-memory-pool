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
from weakref import WeakSet

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_UNSEEN = object()


def tensor_layout(tensors: tuple[torch.Tensor, ...], scalars: tuple) -> tuple:
    """Everything a captured launch sequence bakes in about its inputs."""
    return scalars + tuple(
        (t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride())) for t in tensors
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

    _pools: dict[int, tuple[tuple[int, int], WeakSet[torch.cuda.CUDAGraph]]] = {}
    # cuBLAS keeps a workspace per (handle, stream) for the life of the
    # process, so every capture shares one stream per device.
    _streams: dict[int, torch.cuda.Stream] = {}

    def __init__(
        self,
        name: str,
        max_layouts: int = 8,
        enabled: bool = True,
        keep_graphs: bool = False,
    ):
        self.name = name
        self.max_layouts = max_layouts
        self.enabled = (
            enabled and os.environ.get("VLLM_DISABLE_LAYOUT_GRAPH", "0") != "1"
        )
        self.keep_graphs = keep_graphs
        self.graphs: OrderedDict[tuple, torch.cuda.CUDAGraph | None] = OrderedDict()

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
        graph = self.graphs.get(key, _UNSEEN)
        if graph is not _UNSEEN:
            if len(self.graphs) > 1:
                self.graphs.move_to_end(key)
            if graph is None:
                graph = self._capture(fn, key)
            if before_replay is not None:
                before_replay(graph)
            graph.replay()
            return
        self.graphs[key] = None
        if len(self.graphs) > self.max_layouts:
            self.graphs.popitem(last=False)
        fn()

    def _capture(self, fn: Callable[[], object], key: tuple) -> torch.cuda.CUDAGraph:
        cls = type(self)
        current = torch.cuda.current_stream()
        pool_state = cls._pools.get(current.device_index)
        # An opaque handle does not keep the allocator pool alive after eviction.
        if pool_state is None or not pool_state[1]:
            pool_state = (torch.cuda.graph_pool_handle(), WeakSet())
            cls._pools[current.device_index] = pool_state
        pool, pool_graphs = pool_state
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
        try:
            with torch.cuda.stream(stream):
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    fn()
                except BaseException:
                    try:
                        graph.capture_end()
                    except Exception:
                        logger.exception(
                            "Layout graph cleanup failed for %s", self.name
                        )
                    raise
                else:
                    graph.capture_end()
            current.wait_stream(stream)
            if self.keep_graphs:
                graph.instantiate()
        except Exception:
            logger.exception("Layout graph capture failed for %s", self.name)
            self.enabled = False
            self.graphs.clear()
            # Failed capture may leave RNG state unusable even on an idle stream.
            raise
        pool_graphs.add(graph)
        self.graphs[key] = graph
        return graph
