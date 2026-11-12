# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer-APC eviction ring reservation and drain protocol."""

import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.unified_kv.peer_fetch import (
    SWAPPED_RING_BLOCK_BITS,
    PeerFetchProducerHost,
    decode_swapped_ring_entry,
)

CAPACITY = 16


def signed_u32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value if value < 0x80000000 else value - 0x100000000


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ]
)
def host(request) -> PeerFetchProducerHost:
    # The drain needs no resident kernel or extension, including on CPU.
    instance = PeerFetchProducerHost.__new__(PeerFetchProducerHost)
    ring = torch.full((3 + CAPACITY,), -1, dtype=torch.int32, device=request.param)
    ring[0:3] = 0
    instance._swapped_block_ring = ring
    instance._swapped_ring_read = 0
    return instance


def engine_append(host: PeerFetchProducerHost, block_ids: list[int]) -> None:
    """Model bounded reservation; overflow never reserves or overwrites a slot."""
    ring = host._swapped_block_ring
    for block_id in block_ids:
        pos = int(ring[0].item()) & 0xFFFFFFFF
        host_read = int(ring[2].item()) & 0xFFFFFFFF
        if (pos - host_read) & 0xFFFFFFFF >= CAPACITY:
            ring[1] = signed_u32(int(ring[1].item()) + 1)
            continue
        ring[0] = signed_u32(pos + 1)
        ring[3 + (pos % CAPACITY)] = block_id
    if ring.is_cuda:
        torch.cuda.synchronize(ring.device)


def test_drain_returns_appended_ids_once(host):
    engine_append(host, [7, 11, 13])
    ids, overflowed = host.drain_swapped_block_ring()
    assert ids == (7, 11, 13)
    assert overflowed is False
    assert host.drain_swapped_block_ring() == ((), False)


def test_drain_stops_at_reserved_but_unwritten_hole(host):
    ring = host._swapped_block_ring
    ring[0] = 3
    ring[3] = 7
    ring[5] = 13

    ids, overflowed = host.drain_swapped_block_ring()
    assert ids == (7,)
    assert overflowed is False
    assert host._swapped_ring_read == 1

    ring[4] = 11
    assert host.drain_swapped_block_ring() == ((11, 13), False)
    assert host._swapped_ring_read == 3


def test_drain_wraps_around_the_ring(host):
    engine_append(host, list(range(CAPACITY)))
    assert host.drain_swapped_block_ring() == (tuple(range(CAPACITY)), False)
    engine_append(host, [100, 101])
    assert host.drain_swapped_block_ring() == ((100, 101), False)
    assert host._swapped_ring_read == CAPACITY + 2


def test_reused_slot_waits_for_reserved_writer_before_advancing(host):
    engine_append(host, list(range(CAPACITY)))
    host.drain_swapped_block_ring()
    ring = host._swapped_block_ring
    # A new writer reserves a reused slot, then pauses before publishing its ID.
    ring[0] = CAPACITY + 1
    assert host.drain_swapped_block_ring() == ((), False)
    assert host._swapped_ring_read == CAPACITY
    assert int(ring[2].item()) == CAPACITY

    ring[3] = 999
    assert host.drain_swapped_block_ring() == ((999,), False)
    assert host._swapped_ring_read == CAPACITY + 1


def test_full_ring_preserves_reserved_writer_and_unread_entries(host):
    ring = host._swapped_block_ring
    ring[0] = 1  # The oldest writer pauses after reserving slot zero.
    engine_append(host, list(range(1, CAPACITY + 5)))
    assert int(ring[0].item()) == CAPACITY
    assert int(ring[1].item()) == 5
    assert int(ring[3].item()) == -1
    assert host.drain_swapped_block_ring() == ((), True)
    assert host._swapped_ring_read == 0

    ring[3] = 999
    assert host.drain_swapped_block_ring() == (
        (999, *range(1, CAPACITY)),
        False,
    )
    engine_append(host, [200])
    assert host.drain_swapped_block_ring() == ((200,), False)


def test_overflow_is_reported_once_without_advancing_append_cursor(host):
    engine_append(host, list(range(CAPACITY + 5)))
    ring = host._swapped_block_ring
    assert int(ring[0].item()) == CAPACITY
    assert host.drain_swapped_block_ring() == (tuple(range(CAPACITY)), True)
    assert host.drain_swapped_block_ring() == ((), False)
    engine_append(host, [200])
    assert host.drain_swapped_block_ring() == ((200,), False)


def test_drain_takes_a_wrapped_backlog_up_to_its_first_hole():
    capacity = 1 << 12
    host = PeerFetchProducerHost.__new__(PeerFetchProducerHost)
    ring = torch.full((3 + capacity,), -1, dtype=torch.int32)
    host._swapped_block_ring = ring
    # The previous lap ended 100 entries before the ring's end.
    start = capacity - 100
    ring[0:3] = torch.tensor([start, 0, start], dtype=torch.int32)
    host._swapped_ring_read = start
    entries = torch.arange(capacity, dtype=torch.int32) * 7
    for i, value in enumerate(entries.tolist()):
        ring[3 + (start + i) % capacity] = value
    ring[0] = start + capacity
    hole = 3 + (start + capacity - 10) % capacity
    ring[hole] = -1

    ids, overflowed = host.drain_swapped_block_ring()
    assert ids == tuple(entries[: capacity - 10].tolist())
    assert overflowed is False
    assert host._swapped_ring_read == start + capacity - 10
    assert int(ring[2].item()) == start + capacity - 10
    assert int((ring[3:] != -1).sum()) == 9

    ring[hole] = int(entries[capacity - 10])
    assert host.drain_swapped_block_ring() == (
        tuple(entries[capacity - 10 :].tolist()),
        False,
    )
    assert bool((ring[3:] == -1).all())


def test_negotiator_evicts_each_overwritten_slot_once():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (  # noqa: E501
        PeerFetchNegotiator,
    )

    def host(entries: tuple[int, ...], overflowed: bool) -> SimpleNamespace:
        return SimpleNamespace(drain_swapped_block_ring=lambda: (entries, overflowed))

    def entry(layer: int, block: int) -> int:
        return (layer << SWAPPED_RING_BLOCK_BITS) | block

    negotiator = PeerFetchNegotiator.__new__(PeerFetchNegotiator)
    negotiator._hosts_lock = threading.Lock()
    negotiator._hosts = {
        "a": host((entry(1, 9), entry(0, 9), entry(1, 9), entry(1, 9)), False),
        "b": host((entry(1, 9), entry(2, 4)), True),
    }
    assert negotiator.drain_swapped_block_rings() == (
        ((1, 9), (0, 9), (1, 9), (2, 4)),
        True,
    )


@pytest.mark.parametrize("start", [0x7FFFFFFE, 0xFFFFFFFE])
def test_drain_crosses_signed_and_unsigned_cursor_boundaries(host, start):
    ring = host._swapped_block_ring
    ring[0] = signed_u32(start)
    ring[2] = signed_u32(start)
    host._swapped_ring_read = start
    engine_append(host, [7, 11, 13, 17])
    assert host.drain_swapped_block_ring() == ((7, 11, 13, 17), False)
    assert host._swapped_ring_read == (start + 4) & 0xFFFFFFFF
    assert int(ring[2].item()) == signed_u32(start + 4)
    assert host.drain_swapped_block_ring() == ((), False)


@pytest.mark.parametrize("entry", [-2, -3])
def test_drain_rejects_entries_from_the_old_ring_protocol(host, entry):
    ring = host._swapped_block_ring
    ring[0] = 1
    ring[3] = entry
    with pytest.raises(RuntimeError, match="eviction ring"):
        host.drain_swapped_block_ring()
    assert host._swapped_ring_read == 0


def test_drain_rejects_over_reserved_tail(host):
    host._swapped_block_ring[0] = CAPACITY + 1
    with pytest.raises(RuntimeError, match="reserved beyond capacity"):
        host.drain_swapped_block_ring()
    assert host._swapped_ring_read == 0


def test_drain_rejects_non_power_of_two_capacity(host):
    host._swapped_block_ring = host._swapped_block_ring[:-1]
    with pytest.raises(RuntimeError, match="capacity is invalid"):
        host.drain_swapped_block_ring()


@pytest.mark.parametrize(
    "layer,block",
    [(0, 0), (0, 25), (3, 7), (31, (1 << SWAPPED_RING_BLOCK_BITS) - 1), (255, 1024)],
)
def test_ring_entry_round_trips_layer_and_block(layer, block):
    entry = (layer << SWAPPED_RING_BLOCK_BITS) | block
    assert 0 <= entry < 1 << 31
    assert decode_swapped_ring_entry(entry) == (layer, block)


def test_worker_maps_ring_ordinals_to_kv_cache_groups():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

    worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["indexer.0", "indexer.1"]),
                SimpleNamespace(layer_names=["c4a.2"]),
                SimpleNamespace(layer_names=["c4a.4"]),
            ]
        )
    )
    negotiator = SimpleNamespace(
        packed_layout=lambda: SimpleNamespace(
            layer_index_by_name={"c4a.2": 0, "c4a.4": 1}
        )
    )
    map_slots = NixlBaseConnectorWorker._swapped_slot_groups

    assert map_slots(worker, negotiator, ()) == ((), False)
    mapped, unmapped = map_slots(worker, negotiator, ((1, 9), (0, 9), (1, 9)))
    assert sorted(mapped) == [(1, 9), (2, 9)]
    assert unmapped is False
    # An ordinal the layout does not know cannot be evicted precisely.
    assert map_slots(worker, negotiator, ((0, 3), (5, 3))) == (((1, 3),), True)
