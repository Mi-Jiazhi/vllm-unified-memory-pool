# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Static-warm page pins held until the producer ACKs the warm release.

Under conservation the producer marks each warm page's row decode-owned and
releases its physical block based on the consumer's ownership claim. The claim
travels asynchronously: if the consumer evicted a warm page before the claim
lands, both sides lose the content and the next fetch faults
UKV_FAULT_ROW_OWNED_BY_DECODE. Pinning the static warm set in the consumer LRU
until the ACK closes that window: a pinned page can be neither a remap victim
nor a remap incoming, so it cannot leave D residency while the claim is in
flight.
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
# (request_id, generation, group_idx) -> pinned logical pages
_PINS: dict[tuple[str, int, int], frozenset[int]] = {}


def register_warm_pins(
    request_id: str, generation: int, pages_by_group: dict[int, tuple[int, ...]]
) -> None:
    """Pin a request's static warm set until the release is ACKed."""
    with _lock:
        for group_idx, pages in pages_by_group.items():
            if pages:
                _PINS[(request_id, int(generation), int(group_idx))] = frozenset(
                    int(page) for page in pages
                )


def release_warm_pins(request_id: str) -> None:
    """Unpin every warm page of a request (ACK, teardown, or terminal)."""
    with _lock:
        for key in [key for key in _PINS if key[0] == request_id]:
            del _PINS[key]


def warm_pin_keys(
    *, layer_name: str, group_idx: int
) -> frozenset[tuple[str, int, str, int, int]]:
    """Warm pins in one KV group, shaped like pending-remap pin keys."""
    with _lock:
        return frozenset(
            (request_id, generation, layer_name, group, page)
            for (request_id, generation, group), pages in _PINS.items()
            if group == group_idx
            for page in pages
        )
