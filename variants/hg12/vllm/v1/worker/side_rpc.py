# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run queued out-of-band worker RPCs while the worker waits on the device.

A multiproc worker takes RPCs one at a time, so an RPC the engine sends while
the worker has earlier ``execute_model`` calls queued waits for all of them.
With ``VLLM_WORKER_SIDE_RPCS`` the worker registers a poller here; code that
waits on the device calls :func:`poll`, which reads the queued messages, runs
the listed methods at once and keeps the rest for the busy loop in order.
"""

from collections.abc import Callable

_poller: Callable[[], None] | None = None


def set_poller(poller: Callable[[], None] | None) -> None:
    global _poller
    _poller = poller


def poll() -> None:
    """Run the side RPCs queued so far; a no-op without a registered poller."""
    if _poller is not None:
        _poller()
