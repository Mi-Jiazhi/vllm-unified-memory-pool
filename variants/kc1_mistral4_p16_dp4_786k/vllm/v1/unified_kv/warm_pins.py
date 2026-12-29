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

import numpy as np
import torch

_lock = threading.Lock()
# (request_id, generation, group_idx) -> pinned logical pages
_PINS: dict[tuple[str, int, int], tuple[int, ...]] = {}
# (request_id, generation, group_idx) -> 1D contiguous int64 CPU tensor for
# zero-PyLong-unboxing ingestion in C++ prepare_writeback_step.
_PIN_TENSORS: dict[tuple[str, int, int], torch.Tensor] = {}
# group_idx -> {(request_id, generation): pages}. Replaced, never mutated, on
# every change, so readers get an immutable snapshot without the lock; decode
# looks it up once per partial layer.
_BY_GROUP: dict[int, dict[tuple[str, int], tuple[int, ...]]] = {}
_EMPTY: dict[tuple[str, int], tuple[int, ...]] = {}
# (layer_name, group_idx) -> (revision, warm_pin_keys result)
_KEYS: dict[tuple[str, int], tuple[int, frozenset]] = {}
_REVISION = 0


def warm_pin_revision() -> int:
    return _REVISION


def warm_pin_snapshot() -> tuple[int, dict[tuple[str, int, int], tuple[int, ...]]]:
    """Snapshot immutable page lists with a revision for step preparation."""
    with _lock:
        return _REVISION, _PINS.copy()


def warm_pin_tensor_snapshot() -> tuple[int, dict[tuple[str, int, int], torch.Tensor]]:
    """Snapshot pre-built int64 CPU tensors with a revision for C++ step prep."""
    with _lock:
        return _REVISION, _PIN_TENSORS.copy()


def register_warm_pins(
    request_id: str,
    generation: int,
    pages_by_group: dict[int, tuple[int, ...]],
    *,
    presorted: bool = False,
    page_arrays_by_group: dict[int, np.ndarray] | None = None,
) -> None:
    """Pin a request's static warm set until the release is ACKed."""
    global _REVISION
    gen = int(generation)
    new_entries: list[tuple[int, tuple[int, ...], torch.Tensor]] = []
    for group_idx, pages in pages_by_group.items():
        if len(pages) == 0:
            continue
        group = int(group_idx)
        pinned = (
            pages
            if presorted and type(pages) is tuple
            else tuple(sorted({int(page) for page in pages}))
        )
        if not pinned:
            continue
        arr = (
            page_arrays_by_group.get(group)
            if page_arrays_by_group is not None
            else None
        )
        if arr is not None and arr.size == len(pinned):
            tensor = torch.from_numpy(arr.astype(np.int64, copy=False))
        else:
            tensor = torch.from_numpy(np.asarray(pinned, dtype=np.int64))
        new_entries.append((group, pinned, tensor))
    if not new_entries:
        return
    with _lock:
        for group, pinned, tensor in new_entries:
            key = (request_id, gen, group)
            _PINS[key] = pinned
            _PIN_TENSORS[key] = tensor
            by_req = dict(_BY_GROUP.get(group, _EMPTY))
            by_req[(request_id, gen)] = pinned
            _BY_GROUP[group] = by_req
        _REVISION += 1


def release_warm_pins(request_id: str) -> None:
    """Unpin every warm page of a request (ACK, teardown, or terminal)."""
    global _REVISION
    with _lock:
        stale = [key for key in _PINS if key[0] == request_id]
        if not stale:
            return
        for key in stale:
            del _PINS[key]
            _PIN_TENSORS.pop(key, None)
            _, generation, group = key
            by_req = dict(_BY_GROUP.get(group, _EMPTY))
            by_req.pop((request_id, generation), None)
            if by_req:
                _BY_GROUP[group] = by_req
            else:
                _BY_GROUP.pop(group, None)
        _REVISION += 1


def warm_pin_groups(group_idx: int) -> dict[tuple[str, int], tuple[int, ...]]:
    """One group's sorted pins, as a read-only snapshot shared by callers."""
    return _BY_GROUP.get(group_idx, _EMPTY)


def warm_pin_keys(
    *, layer_name: str, group_idx: int
) -> frozenset[tuple[str, int, str, int, int]]:
    """Warm pins in one KV group, shaped like pending-remap pin keys."""
    with _lock:
        cached = _KEYS.get((layer_name, group_idx))
        if cached is not None and cached[0] == _REVISION:
            return cached[1]
        keys = frozenset(
            (request_id, generation, layer_name, group_idx, page)
            for (request_id, generation), pages in _BY_GROUP.get(
                group_idx, _EMPTY
            ).items()
            for page in pages
        )
        _KEYS[(layer_name, group_idx)] = (_REVISION, keys)
        return keys
