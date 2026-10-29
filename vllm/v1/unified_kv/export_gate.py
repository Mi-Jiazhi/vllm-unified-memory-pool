# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Owner-binding gate for prompt exports taken at the producer handoff.

A store export copies pages from physical producer blocks, asynchronously.
Under pool conservation the consumer's writebacks are the only writer of a
producer's prompt pages: once the consumer starts swapping, a cold page's
block receives another logical page's bytes. An export still reading that
block would store the old key with the new bytes, and nothing invalidates a
store key. The consumer starts swapping only after the producer acknowledges
its owner binding, so a producer rank that withholds the acknowledgement
until its own copy has read every page exports exactly the prefill bytes.

Per request and rank: ``EXPECTED`` (an export is queued) -> ``IN_FLIGHT``
(the copy started) -> ``RELEASED`` (the copy ended, or was given up before
it started). Only ``EXPECTED`` times out; a released request's copy may no
longer start, and an ``IN_FLIGHT`` copy is never released early.
"""

from __future__ import annotations

import enum
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

# An export reading longer than this is reported, but still holds the gate.
SLOW_EXPORT_S = 30.0
# Entries keyed only by request id (the copy ran before its hold arrived, or
# the hold was never pushed) are dropped this long after they were released.
_ORPHAN_TTL_S = 3600.0


class GateState(enum.Enum):
    EXPECTED = "expected"
    IN_FLIGHT = "in_flight"
    RELEASED = "released"


@dataclass
class _Entry:
    request_id: str
    state: GateState
    deadline: float
    prefill_request_id: int | None = None
    started: float | None = None
    released: float | None = None
    first_refused: float | None = None
    slow_reported: bool = False
    release_logged: bool = False


class HandoffExportGate:
    """Process-wide gate between one rank's handoff exports and its owner ACKs.

    The NIXL negotiator keys requests by producer request id (``hold``,
    ``may_bind``, ``forget``); the Mooncake send thread by engine request id
    (``start``, ``finish``). Thread-safe.
    """

    def __init__(
        self,
        expect_timeout_s: float,
        *,
        bypass: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._expect_timeout_s = expect_timeout_s
        self._bypass = bypass
        self._clock = clock
        self._lock = threading.Lock()
        self._by_request: dict[str, _Entry] = {}
        self._by_prefill_id: dict[int, _Entry] = {}

    def hold(self, prefill_request_id: int, request_id: str) -> None:
        """Withhold the request's owner binding until its export ends."""
        now = self._clock()
        with self._lock:
            self._drop_orphans(now)
            entry = self._by_request.get(request_id)
            if entry is None:
                entry = _Entry(
                    request_id, GateState.EXPECTED, now + self._expect_timeout_s
                )
                self._by_request[request_id] = entry
            entry.prefill_request_id = int(prefill_request_id)
            self._by_prefill_id[int(prefill_request_id)] = entry

    def start(self, request_id: str) -> bool:
        """Claim the copy; False if the gate already let the consumer bind."""
        now = self._clock()
        with self._lock:
            entry = self._by_request.get(request_id)
            if entry is None:
                self._by_request[request_id] = _Entry(
                    request_id, GateState.IN_FLIGHT, math.inf, started=now
                )
                return True
            if entry.state is GateState.RELEASED:
                return False
            entry.state = GateState.IN_FLIGHT
            entry.started = now
            return True

    def finish(self, request_id: str) -> None:
        """The copy stopped reading (successfully or not)."""
        now = self._clock()
        with self._lock:
            entry = self._by_request.get(request_id)
            if entry is not None and entry.state is not GateState.RELEASED:
                entry.state = GateState.RELEASED
                entry.released = now

    def may_bind(self, prefill_request_id: int) -> bool:
        """Whether the request's owner binding may be acknowledged now."""
        if self._bypass:
            return True
        now = self._clock()
        with self._lock:
            entry = self._by_prefill_id.get(int(prefill_request_id))
            if entry is None:
                return True
            if entry.state is GateState.EXPECTED and now >= entry.deadline:
                entry.state = GateState.RELEASED
                entry.released = now
                logger.warning(
                    "UKV handoff export gate expired before the export "
                    "started: request=%d engine_request=%s timeout_s=%.1f",
                    entry.prefill_request_id,
                    entry.request_id,
                    self._expect_timeout_s,
                )
            if entry.state is GateState.RELEASED:
                if not entry.release_logged:
                    entry.release_logged = True
                    waited = (
                        0.0
                        if entry.first_refused is None
                        else now - entry.first_refused
                    )
                    logger.info(
                        "UKV handoff export gate released: request=%d waited_s=%.3f",
                        entry.prefill_request_id,
                        waited,
                    )
                return True
            if entry.first_refused is None:
                entry.first_refused = now
            if (
                entry.state is GateState.IN_FLIGHT
                and entry.started is not None
                and now - entry.started > SLOW_EXPORT_S
                and not entry.slow_reported
            ):
                entry.slow_reported = True
                logger.error(
                    "UKV handoff export still reading after %.1fs; the owner "
                    "binding of request %d stays withheld",
                    now - entry.started,
                    entry.prefill_request_id,
                )
            logger.debug(
                "UKV handoff export gate withholds request %d (%s)",
                entry.prefill_request_id,
                entry.state.value,
            )
            return False

    def forget(self, prefill_request_id: int) -> None:
        """Drop a retired request."""
        with self._lock:
            entry = self._by_prefill_id.pop(int(prefill_request_id), None)
            if entry is not None and self._by_request.get(entry.request_id) is entry:
                del self._by_request[entry.request_id]

    def state(self, request_id: str) -> GateState | None:
        with self._lock:
            entry = self._by_request.get(request_id)
            return None if entry is None else entry.state

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_request)

    def _drop_orphans(self, now: float) -> None:
        stale = [
            request_id
            for request_id, entry in self._by_request.items()
            if entry.prefill_request_id is None
            and entry.released is not None
            and now - entry.released > _ORPHAN_TTL_S
        ]
        for request_id in stale:
            del self._by_request[request_id]


_GATE: HandoffExportGate | None = None
_GATE_LOCK = threading.Lock()


def get_handoff_export_gate() -> HandoffExportGate:
    """The gate shared by this worker process's NIXL and Mooncake connectors."""
    global _GATE
    with _GATE_LOCK:
        if _GATE is None:
            from vllm.v1.unified_kv.config import get_unified_kv_config

            bypass = os.environ.get("UKV_INJECT_HANDOFF_GATE_OFF") == "1"
            if bypass:
                logger.warning(
                    "UKV_INJECT_HANDOFF_GATE_OFF=1 (test only): handoff exports "
                    "no longer hold owner bindings; consumer writebacks can "
                    "corrupt the exported pages"
                )
            _GATE = HandoffExportGate(
                get_unified_kv_config().store_export_gate_expect_timeout_s,
                bypass=bypass,
            )
        return _GATE


def peek_handoff_export_gate() -> HandoffExportGate | None:
    """The process gate if a handoff export ever needed it, else None."""
    return _GATE


def reset_handoff_export_gate() -> None:
    """Drop the process gate (test isolation only)."""
    global _GATE
    with _GATE_LOCK:
        _GATE = None
