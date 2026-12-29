# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading

import pytest

from vllm.v1.unified_kv import patch_worker as pw

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _reset_singleton(monkeypatch):
    monkeypatch.setattr(pw, "_WORKER", None)
    monkeypatch.delenv("UNIFIED_KV_ASYNC_BT_PATCH", raising=False)
    yield
    worker = pw._WORKER
    if worker is not None:
        worker.flush()


def test_submit_patch_runs_on_background_thread():
    calls = []

    def record():
        calls.append(threading.current_thread().name)

    pw.submit_patch(record)
    pw.flush_patches()
    assert calls == ["ukv-bt-patch"]


def test_flush_waits_for_all_submitted_patches():
    release = threading.Event()
    entered = threading.Event()
    order = []

    def blocker():
        entered.set()
        release.wait()
        order.append("blocker")

    def follower():
        order.append("follower")

    pw.submit_patch(blocker)
    pw.submit_patch(follower)
    entered.wait()
    # The follower is still queued behind the blocker.
    assert order == []
    release.set()
    pw.flush_patches()
    assert order == ["blocker", "follower"]


def test_flush_reraises_first_patch_error():
    def boom():
        raise ValueError("patch failed")

    pw.submit_patch(boom)
    pw.submit_patch(lambda: None)
    with pytest.raises(ValueError, match="patch failed"):
        pw.flush_patches()
    # The error is cleared once surfaced; later flushes stay quiet.
    pw.flush_patches()


def test_disabled_mode_runs_inline(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_ASYNC_BT_PATCH", "0")
    calls = []

    def record():
        calls.append(threading.current_thread().name)

    pw.submit_patch(record)
    assert len(calls) == 1
    assert calls[0] != "ukv-bt-patch"
    # Inline mode needs no barrier.
    pw.flush_patches()
    assert len(calls) == 1
