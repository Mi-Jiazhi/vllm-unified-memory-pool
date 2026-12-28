# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.utils import spawn_new_process_for_each_test
from vllm.compilation.layout_graph import LayoutGraphCache


@pytest.fixture
def mock_capture(monkeypatch):
    from vllm.v1.unified_kv import worker_placement

    graphs = []
    stream = SimpleNamespace(device_index=0, wait_stream=Mock())

    class Graph:
        def __init__(self, keep_graph=False):
            self.capture_begin = Mock()
            self.capture_end = Mock()
            self.instantiate = Mock()
            self.replay = Mock()
            graphs.append(self)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", Mock(return_value=(1, 1)))
    monkeypatch.setattr(LayoutGraphCache, "_streams", {})
    monkeypatch.setattr(LayoutGraphCache, "_pools", {}, raising=False)
    monkeypatch.setattr(
        worker_placement, "drain_pending_writeback_submit", lambda: None
    )
    return graphs


def test_capture_and_replay(mock_capture):
    cache = LayoutGraphCache("test", keep_graphs=True)
    fn = Mock()
    before_replay = Mock()
    for _ in range(3):
        cache.run(fn, (), before_replay=before_replay)
    graph = mock_capture[0]
    assert fn.call_count == 2
    graph.capture_begin.assert_called_once()
    graph.capture_end.assert_called_once()
    graph.instantiate.assert_called_once()
    assert graph.replay.call_count == 2
    assert before_replay.call_count == 2


def test_pool_reused_while_a_graph_is_alive(mock_capture):
    first = LayoutGraphCache("first")
    second = LayoutGraphCache("second")
    fn = Mock()
    for cache in (first, second):
        cache.run(fn, ())
        cache.run(fn, ())
    assert torch.cuda.graph_pool_handle.call_count == 1
    first.graphs.clear()
    first.run(fn, (), scalars=(1,))
    first.run(fn, (), scalars=(1,))
    assert torch.cuda.graph_pool_handle.call_count == 1


def test_pool_renewed_after_last_graph_dies(mock_capture):
    cache = LayoutGraphCache("test", max_layouts=1)
    fn = Mock()
    cache.run(fn, ())
    cache.run(fn, ())
    assert torch.cuda.graph_pool_handle.call_count == 1
    mock_capture.clear()
    cache.run(fn, (), scalars=(1,))
    assert not LayoutGraphCache._pools[0][1]
    cache.run(fn, (), scalars=(1,))
    assert torch.cuda.graph_pool_handle.call_count == 2


def test_pools_are_device_local(mock_capture, monkeypatch):
    cache = LayoutGraphCache("test")
    fn = Mock()
    cache.run(fn, ())
    cache.run(fn, ())
    stream = SimpleNamespace(device_index=1, wait_stream=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    cache.run(fn, (), scalars=(1,))
    cache.run(fn, (), scalars=(1,))
    assert torch.cuda.graph_pool_handle.call_count == 2
    assert set(LayoutGraphCache._pools) == {0, 1}


@pytest.mark.parametrize("failure", ["begin", "body", "end", "instantiate"])
def test_capture_failure_is_not_retried(mock_capture, monkeypatch, failure):
    cache = LayoutGraphCache("test", keep_graphs=True)
    fn = Mock()
    cache.run(fn, ())
    error = RuntimeError(failure)
    graph_type = torch.cuda.CUDAGraph

    def make_graph(**kwargs):
        graph = graph_type(**kwargs)
        if failure == "body":
            fn.side_effect = error
        else:
            name = {
                "begin": "capture_begin",
                "end": "capture_end",
                "instantiate": "instantiate",
            }[failure]
            getattr(graph, name).side_effect = error
        return graph

    monkeypatch.setattr(torch.cuda, "CUDAGraph", make_graph)
    with pytest.raises(RuntimeError, match=failure) as exc:
        cache.run(fn, ())
    assert exc.value is error
    graph = mock_capture[0]
    assert fn.call_count == (1 if failure == "begin" else 2)
    assert graph.capture_end.call_count == (0 if failure == "begin" else 1)
    graph.replay.assert_not_called()


def test_body_error_survives_cleanup_error(mock_capture, monkeypatch):
    cache = LayoutGraphCache("test")
    fn = Mock()
    cache.run(fn, ())
    error = RuntimeError("body")
    graph_type = torch.cuda.CUDAGraph

    def make_graph(**kwargs):
        graph = graph_type(**kwargs)
        graph.capture_end.side_effect = RuntimeError("cleanup")
        fn.side_effect = error
        return graph

    monkeypatch.setattr(torch.cuda, "CUDAGraph", make_graph)
    with pytest.raises(RuntimeError, match="body") as exc:
        cache.run(fn, ())
    assert exc.value is error
    assert mock_capture[0].capture_end.call_count == 1
    assert fn.call_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("keep_graphs", [False, True])
@pytest.mark.parametrize("purge_unused_pools", [False, True])
@spawn_new_process_for_each_test
def test_cuda_recapture_after_last_graph_eviction(keep_graphs, purge_unused_pools):
    torch.cuda.set_device(0)
    cache = LayoutGraphCache("eviction", max_layouts=1, keep_graphs=keep_graphs)
    x = torch.ones(1024, device="cuda")
    out = torch.empty_like(x)
    random = torch.empty_like(x)

    def fn():
        out.copy_(x.sin() + x.cos())

    for layout in range(8):
        x.fill_(layout + 1)
        cache.run(fn, (x, out), scalars=(layout,))
        torch.cuda.synchronize()
        if purge_unused_pools:
            torch.cuda.empty_cache()
        cache.run(fn, (x, out), scalars=(layout,))
        cache.run(fn, (x, out), scalars=(layout,))
        random.exponential_()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, x.sin() + x.cos())
        assert cache.enabled
        assert all(graph is not None for graph in cache.graphs.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@spawn_new_process_for_each_test
def test_cuda_pool_survives_other_cache_eviction():
    torch.cuda.set_device(0)
    first = LayoutGraphCache("first", max_layouts=1)
    second = LayoutGraphCache("second", max_layouts=1)
    x = torch.ones(1024, device="cuda")
    out = torch.empty_like(x)
    random = torch.empty_like(x)

    def fn():
        out.copy_(x.sin() + x.cos())

    for cache in (first, second):
        cache.run(fn, (x, out))
        cache.run(fn, (x, out))
    first.graphs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for cache in (first, second):
        cache.run(fn, (x, out), scalars=(1,))
        cache.run(fn, (x, out), scalars=(1,))
        cache.run(fn, (x, out), scalars=(1,))
        random.exponential_()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, x.sin() + x.cos())
        assert cache.enabled
