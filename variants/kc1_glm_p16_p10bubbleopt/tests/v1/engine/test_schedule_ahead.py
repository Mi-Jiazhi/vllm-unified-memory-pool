# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_ENGINE_SCHEDULE_AHEAD: the batch queue dispatches the next batch
before it processes the oldest batch's output."""

import queue
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from vllm.v1.engine.core import EngineCore


def _done(value):
    future: Future = Future()
    future.set_result(value)
    return future


class _Scheduler:
    def __init__(self, events, num_batches):
        self.events = events
        self.left = num_batches
        self.count = 0

    def has_requests(self):
        return self.left > 0

    def should_drain_before_schedule(self):
        return False

    def schedule(self, throttle):
        self.count += 1
        self.left -= 1
        self.events.append(("schedule", self.count))
        return SimpleNamespace(
            num_scheduled_tokens={"r": 1},
            total_num_scheduled_tokens=1,
            pending_structured_output_tokens=False,
            index=self.count,
        )

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def run_post_dispatch_work(self, dispatched=True):
        self.events.append(("post", dispatched))

    def update_from_output(self, scheduler_output, model_output):
        self.events.append(("update", scheduler_output.index))
        return {}


class _Executor:
    def execute_model(self, scheduler_output, non_block):
        return _done(None)

    def sample_tokens(self, grammar_output, non_block):
        return _done(object())


def _engine(events, num_batches, size=3):
    engine = object.__new__(EngineCore)
    engine.batch_queue = deque(maxlen=size)
    engine.batch_queue_size = size
    engine.scheduler = _Scheduler(events, num_batches)
    engine.model_executor = _Executor()
    engine.is_ec_consumer = True
    engine.is_pooling_model = False
    engine.aborts_queue = queue.Queue()
    engine.check_for_draft_tokens = False
    engine.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(enable_logging_iteration_details=False)
    )
    engine._flush_pending_peer_fetch_installs = lambda: None
    return engine


def _run(engine, steps):
    for _ in range(steps):
        engine.step_with_batch_queue()


@pytest.mark.parametrize("ahead", [False, True])
def test_next_batch_dispatched_before_oldest_output_is_processed(monkeypatch, ahead):
    monkeypatch.setenv("VLLM_ENGINE_SCHEDULE_AHEAD", "1" if ahead else "0")
    events: list = []
    engine = _engine(events, num_batches=6)
    _run(engine, 8)
    order = [e for e in events if e[0] != "post"]
    assert [e[1] for e in order if e[0] == "update"] == [1, 2, 3, 4, 5, 6]
    assert not engine.batch_queue
    for k in (1, 2, 3):
        scheduled = order.index(("schedule", k + 3))
        updated = order.index(("update", k))
        assert (scheduled < updated) == ahead


def test_post_dispatch_work_waits_for_the_ahead_dispatch(monkeypatch):
    monkeypatch.setenv("VLLM_ENGINE_SCHEDULE_AHEAD", "1")
    events: list = []
    engine = _engine(events, num_batches=6)
    _run(engine, 4)
    # Once the queue is full, work queued for after the next dispatch must
    # not run before the wait that precedes that dispatch.
    steady = events[events.index(("schedule", 4)) - 2 :]
    assert ("post", False) not in steady
    assert steady.index(("schedule", 5)) < steady.index(("update", 2))
