# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque

import pytest

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.worker import side_rpc


class _Drained(BaseException):
    pass


class _FakeQueue:
    def __init__(self, messages):
        self.messages = deque(messages)

    def ready(self) -> bool:
        return bool(self.messages)

    def dequeue(self, timeout=None, indefinite=False):
        if not self.messages:
            raise _Drained
        return self.messages.popleft()


class _FakeResponses:
    def __init__(self):
        self.replies = []

    def enqueue(self, result):
        self.replies.append(result)


class _FakeWorker:
    def __init__(self):
        self.calls = []

    def execute_model(self, step):
        self.calls.append(("execute_model", step))
        # The device wait inside a step, where queued side RPCs get to run.
        side_rpc.poll()
        return f"out{step}"

    def submit(self, name):
        self.calls.append(("submit", name))
        if name == "bad":
            raise ValueError("bad export")
        return f"ok{name}"


def _make_proc(monkeypatch, messages, side_rpcs="submit"):
    monkeypatch.setattr(envs, "VLLM_WORKER_SIDE_RPCS", side_rpcs, raising=False)
    proc = object.__new__(WorkerProc)
    proc.rank = 0
    proc.rpc_broadcast_mq = _FakeQueue(messages)
    proc.worker_response_mq = _FakeResponses()
    proc.worker = _FakeWorker()
    proc.use_async_scheduling = False
    proc._init_side_rpcs()
    return proc


def _run(proc):
    try:
        with pytest.raises(_Drained):
            proc.worker_busy_loop()
    finally:
        side_rpc.set_poller(None)


def test_side_rpc_runs_during_earlier_step_and_replies_in_order(monkeypatch):
    proc = _make_proc(
        monkeypatch,
        [
            ("execute_model", (1,), {}, None),
            ("execute_model", (2,), {}, None),
            ("submit", ("a",), {}, None),
            ("execute_model", (3,), {}, None),
        ],
    )
    _run(proc)
    assert proc.worker.calls == [
        ("execute_model", 1),
        ("submit", "a"),
        ("execute_model", 2),
        ("execute_model", 3),
    ]
    status = WorkerProc.ResponseStatus.SUCCESS
    assert proc.worker_response_mq.replies == [
        (status, "out1"),
        (status, "out2"),
        (status, "oka"),
        (status, "out3"),
    ]


def test_side_rpc_failure_replies_at_its_position(monkeypatch):
    proc = _make_proc(
        monkeypatch,
        [
            ("execute_model", (1,), {}, None),
            ("submit", ("bad",), {}, None),
            ("execute_model", (2,), {}, None),
        ],
    )
    _run(proc)
    replies = proc.worker_response_mq.replies
    assert [status for status, _ in replies] == [
        WorkerProc.ResponseStatus.SUCCESS,
        WorkerProc.ResponseStatus.FAILURE,
        WorkerProc.ResponseStatus.SUCCESS,
    ]
    assert "bad export" in replies[1][1]


def test_unlisted_methods_keep_queue_order(monkeypatch):
    proc = _make_proc(
        monkeypatch,
        [
            ("execute_model", (1,), {}, None),
            ("submit", ("a",), {}, None),
            ("execute_model", (2,), {}, None),
        ],
        side_rpcs="",
    )
    _run(proc)
    assert proc.worker.calls == [
        ("execute_model", 1),
        ("submit", "a"),
        ("execute_model", 2),
    ]


def test_reply_only_from_output_rank(monkeypatch):
    proc = _make_proc(
        monkeypatch,
        [
            ("execute_model", (1,), {}, None),
            ("submit", ("a",), {}, 1),
            ("execute_model", (2,), {}, None),
        ],
    )
    _run(proc)
    assert [reply for _, reply in proc.worker_response_mq.replies] == ["out1", "out2"]


def test_message_queue_ready_does_not_consume():
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=4
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    writer.wait_until_ready()
    reader.wait_until_ready()
    assert not reader.ready()
    writer.enqueue("small")
    assert reader.ready()
    assert reader.ready()
    assert reader.dequeue(timeout=1) == "small"
    assert not reader.ready()
    # Past max_chunk_bytes the payload goes through the socket.
    big = b"x" * 8192
    writer.enqueue(big)
    assert reader.ready()
    assert reader.dequeue(timeout=1) == big
    assert not reader.ready()
