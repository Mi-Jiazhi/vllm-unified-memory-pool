# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EagerSegmentGraph: capture/replay correctness and fallback behavior."""

from types import SimpleNamespace

import pytest
import torch

from vllm.compilation import monitor
from vllm.forward_context import set_forward_context
from vllm.models.deepseek_v4.common.eager_graph import EagerSegmentGraph

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# The grapher refuses to capture outside a real forward pass (profile/dummy
# runs have no dict-form attention metadata), so tests run inside a minimal
# forward context with dict metadata.
_FAKE_CONFIG = SimpleNamespace(
    parallel_config=SimpleNamespace(data_parallel_size=1, is_moe_model=False),
    compilation_config=SimpleNamespace(
        fast_moe_cold_start=False,
        static_all_moe_layers=False,
        static_forward_context={},
    ),
)


@pytest.fixture(autouse=True)
def _device():
    torch.accelerator.set_device_index(0)


@pytest.fixture(autouse=True)
def _capture_phase(monkeypatch):
    # Tests simulate the startup capture phase; production only sets this flag
    # around capture_model windows, so it defaults to False outside them.
    monkeypatch.setattr(monitor, "cudagraph_capturing_enabled", True)


def _run(grapher, key, inputs, fn, staged=(True, False, False)):
    with set_forward_context({}, _FAKE_CONFIG):
        return grapher.run(key, inputs, fn, list(staged))


def _make_fn(target):
    """A pure kernel cluster: matmul + scale + in-place scatter into target."""

    def fn(x, weight, target_):
        y = torch.nn.functional.relu(x @ weight)
        target_[: y.shape[0]] = y  # in-place write into a persistent buffer
        return y

    return fn


def test_replay_matches_eager_with_fresh_inputs_each_call():
    grapher = EagerSegmentGraph("test")
    weight = torch.randn(64, 64, device="cuda")  # persistent param
    target = torch.zeros(16, 64, device="cuda")  # persistent output buffer

    for step in range(6):
        x = torch.randn(16, 64, device="cuda")  # fresh allocation each call
        out = _run(grapher, "bucket", [x, weight, target], _make_fn(target))
        torch.accelerator.synchronize()
        expected = torch.nn.functional.relu(x @ weight)
        # The returned tensor must track the fresh input on every call,
        # whether it came from the eager first call or a graph replay.
        assert torch.equal(out, expected), f"step {step}"
        assert torch.equal(target[:16], expected), f"step {step} (in-place)"
    assert grapher._entries["bucket"].state == "captured"


def test_stable_input_address_move_falls_back_to_eager():
    grapher = EagerSegmentGraph("test-move")
    x = torch.randn(8, 8, device="cuda")
    target = torch.zeros(8, 8, device="cuda")

    weight = torch.randn(8, 8, device="cuda")
    for _ in range(3):
        _run(grapher, "bucket", [x, weight, target], _make_fn(target))
    entry = grapher._entries["bucket"]
    assert entry.state == "captured"

    # The "persistent" weight buffer is reallocated: the graph's baked
    # pointer is stale, so the call must run eagerly (correct result) and
    # repeated moves permanently disable the graph.
    for _ in range(4):
        weight = torch.randn(8, 8, device="cuda")
        out = _run(grapher, "bucket", [x, weight, target], _make_fn(target))
        torch.accelerator.synchronize()
        assert torch.equal(out, torch.nn.functional.relu(x @ weight))
    assert entry.state == "failed"


def test_distinct_buckets_capture_independently():
    grapher = EagerSegmentGraph("test-buckets")
    weight = torch.randn(8, 8, device="cuda")
    for rows in (4, 8, 4, 8):
        x = torch.randn(rows, 8, device="cuda")
        target = torch.zeros(rows, 8, device="cuda")
        _run(grapher, rows, [x, weight, target], _make_fn(target))
    assert len(grapher._entries) == 2
    x = torch.randn(4, 8, device="cuda")
    target = torch.zeros(4, 8, device="cuda")
    out = _run(grapher, 4, [x, weight, target], _make_fn(target))
    torch.accelerator.synchronize()
    assert torch.equal(out, torch.nn.functional.relu(x @ weight))


def test_kill_switch_disables_capture(monkeypatch):
    monkeypatch.setenv("VLLM_DSV4_EAGER_SEGMENT_GRAPH", "0")
    grapher = EagerSegmentGraph("test-off")
    weight = torch.randn(8, 8, device="cuda")
    target = torch.zeros(8, 8, device="cuda")
    calls = []

    def fn(x, w, t):
        calls.append(1)
        return x @ w

    for _ in range(4):
        _run(
            grapher,
            "bucket",
            [torch.randn(8, 8, device="cuda"), weight, target],
            fn,
        )
    assert len(calls) == 4
    assert grapher._entries == {}


def test_no_capture_without_forward_context():
    grapher = EagerSegmentGraph("test-nofwd")
    weight = torch.randn(8, 8, device="cuda")
    target = torch.zeros(8, 8, device="cuda")
    for _ in range(4):
        grapher.run(
            "bucket",
            [torch.randn(8, 8, device="cuda"), weight, target],
            _make_fn(target),
            [True, False, False],
        )
    assert grapher._entries == {}


def test_no_new_entries_outside_capture_phase(monkeypatch):
    # Outside the startup capture phase, unseen buckets must stay eager and
    # must not allocate graph/staging memory.
    monkeypatch.setattr(monitor, "cudagraph_capturing_enabled", False)
    grapher = EagerSegmentGraph("test-live")
    weight = torch.randn(8, 8, device="cuda")
    target = torch.zeros(8, 8, device="cuda")
    for _ in range(3):
        out = _run(
            grapher,
            "bucket",
            [torch.randn(8, 8, device="cuda"), weight, target],
            _make_fn(target),
        )
        assert out is not None
    assert grapher._entries == {}
