# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host work deferred to points where the model thread blocks anyway.

A pipeline-parallel decode step leaves each stage's model thread waiting for
the other stage (intermediate tensors on later stages, the broadcast of the
sampled tokens on earlier ones). Bounded host work run right before such a
wait overlaps it instead of lengthening the step.
"""

from collections.abc import Callable
import threading
import time

_tasks: list[Callable[[], None]] = []
_lock = threading.Lock()


def register_host_slack_task(task: Callable[[], None]) -> None:
    """Run ``task`` at every slack point until it unregisters itself."""
    with _lock:
        if task not in _tasks:
            _tasks.append(task)


def unregister_host_slack_task(task: Callable[[], None]) -> None:
    if _lock is None or _tasks is None:
        return
    with _lock:
        if task in _tasks:
            _tasks.remove(task)


def has_host_slack_tasks() -> bool:
    """Return whether any host slack task is currently registered."""
    return bool(_tasks)


def run_host_slack_tasks() -> None:
    """Called by the model thread just before it blocks on another stage."""
    if not _tasks:
        return
    with _lock:
        snapshot = tuple(_tasks)
    for task in snapshot:
        task()


def wait_cuda_event_with_slack(event: object, poll_s: float = 0.001) -> None:
    """Synchronize ``event`` while servicing registered host slack tasks."""
    if _tasks and hasattr(event, "query"):
        while not event.query():  # type: ignore[attr-defined]
            run_host_slack_tasks()
            time.sleep(poll_s)
    event.synchronize()  # type: ignore[attr-defined]
