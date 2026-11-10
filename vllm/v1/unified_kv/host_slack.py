# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host work deferred to points where the model thread blocks anyway.

A pipeline-parallel decode step leaves each stage's model thread waiting for
the other stage (intermediate tensors on later stages, the broadcast of the
sampled tokens on earlier ones). Bounded host work run right before such a
wait overlaps it instead of lengthening the step.
"""

from collections.abc import Callable

_tasks: list[Callable[[], None]] = []


def register_host_slack_task(task: Callable[[], None]) -> None:
    """Run ``task`` at every slack point until it unregisters itself."""
    if task not in _tasks:
        _tasks.append(task)


def unregister_host_slack_task(task: Callable[[], None]) -> None:
    if task in _tasks:
        _tasks.remove(task)


def has_host_slack_tasks() -> bool:
    return bool(_tasks)


def run_host_slack_tasks() -> None:
    """Called by the model thread just before it blocks on another stage."""
    if not _tasks:
        return
    for task in tuple(_tasks):
        task()
