# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.unified_kv.replacement import (
    ReplacementPhase,
    ReplacementScratchArena,
    ReplacementTransaction,
    ReplacementTransactionKey,
    ShadowWritebackTransport,
    WritebackRegionGeometry,
)
from vllm.v1.unified_kv.residency import ResidencyKey

pytestmark = pytest.mark.cpu_test


def _key(page: int) -> ResidencyKey:
    return ResidencyKey(0, "request", page)


def _transaction(*, staged_page: int, victim_page: int, target: int):
    return ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=_key(staged_page),
            staged_version=1,
            staged_fetch_epoch=2,
            victim_key=_key(victim_page),
            victim_version=3,
            victim_fetch_epoch=None,
            target_block_id=target,
        )
    )


def _cache() -> torch.Tensor:
    return torch.arange(4 * 2 * 4, dtype=torch.uint8).view(4, 2, 4)


def test_shadow_transport_reserves_before_publish_and_does_not_mutate_live_cache():
    persistent = _cache()
    original = persistent.clone()
    verification = torch.zeros_like(persistent)
    scratch = ReplacementScratchArena(
        num_slots=2,
        storage_block_size=2,
        payload_width=4,
    )
    transport = ShadowWritebackTransport(
        scratch,
        descriptor_slots=1,
        entries_per_descriptor=2,
    )
    first = _transaction(staged_page=5, victim_page=1, target=1)
    second = _transaction(staged_page=6, victim_page=2, target=2)

    reservation = transport.try_reserve(
        [first, second],
        layer_name="layer.0",
        persistent_cache=persistent,
    )
    assert reservation is not None
    assert first.phase == ReplacementPhase.BACKED_UP
    assert second.phase == ReplacementPhase.BACKED_UP
    assert torch.equal(persistent, original)
    assert scratch.free_slots == 0

    descriptor = transport.publish(
        reservation,
        required_fetch_seq=7,
        writeback_seq=8,
    )
    assert descriptor.ready
    assert transport.consume_ready(6, verification) == ()
    assert torch.equal(verification, torch.zeros_like(verification))

    consumed = transport.consume_ready(7, verification)
    assert consumed == (descriptor,)
    assert torch.equal(verification[1], scratch.buffer[0])
    assert torch.equal(verification[2], scratch.buffer[1])
    assert torch.equal(persistent, original)

    transport.retire(descriptor)
    assert scratch.free_slots == 2
    assert transport.free_descriptor_slots == 1


def test_shadow_transport_saturation_becomes_transient_fallback():
    persistent = _cache()
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    transport = ShadowWritebackTransport(
        scratch,
        descriptor_slots=1,
        entries_per_descriptor=1,
    )
    first = _transaction(staged_page=5, victim_page=1, target=1)
    second = _transaction(staged_page=6, victim_page=2, target=2)

    reservation = transport.try_reserve(
        [first],
        layer_name="layer.0",
        persistent_cache=persistent,
    )
    assert reservation is not None
    assert (
        transport.try_reserve(
            [second],
            layer_name="layer.0",
            persistent_cache=persistent,
        )
        is None
    )
    assert transport.transient_fallbacks == 1
    assert second.phase == ReplacementPhase.NEW
    transport.abort(reservation)
    assert scratch.free_slots == 1


def test_shadow_transport_requires_consumption_before_retirement():
    persistent = _cache()
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    transport = ShadowWritebackTransport(
        scratch,
        descriptor_slots=1,
        entries_per_descriptor=1,
    )
    transaction = _transaction(staged_page=5, victim_page=1, target=1)
    reservation = transport.try_reserve(
        [transaction],
        layer_name="layer.0",
        persistent_cache=persistent,
    )
    assert reservation is not None
    descriptor = transport.publish(
        reservation,
        required_fetch_seq=3,
        writeback_seq=4,
    )
    with pytest.raises(RuntimeError, match="unconsumed"):
        transport.retire(descriptor)


def test_shadow_transport_rejects_invalid_sequence_and_capacity():
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    with pytest.raises(ValueError, match="entries_per_descriptor"):
        ShadowWritebackTransport(
            scratch,
            descriptor_slots=1,
            entries_per_descriptor=2,
        )

    transport = ShadowWritebackTransport(
        scratch,
        descriptor_slots=1,
        entries_per_descriptor=1,
    )
    transaction = _transaction(staged_page=5, victim_page=1, target=1)
    reservation = transport.try_reserve(
        [transaction],
        layer_name="layer.0",
        persistent_cache=_cache(),
    )
    assert reservation is not None
    with pytest.raises(ValueError, match="sequences"):
        transport.publish(
            reservation,
            required_fetch_seq=-1,
            writeback_seq=1,
        )
    transport.abort(reservation)


def test_writeback_region_geometry_matches_capacity_formula():
    geometry = WritebackRegionGeometry(
        descriptor_slots=8,
        entries_per_descriptor=4,
        scratch_pages=16,
        descriptor_bytes=256,
        scratch_page_bytes=1024,
        control_bytes=128,
    )

    assert geometry.descriptor_region_bytes == 8 * 256
    assert geometry.scratch_region_bytes == 16 * 1024
    assert geometry.total_bytes == 8 * 256 + 16 * 1024 + 128


def test_shadow_transport_requires_ordered_writeback_sequences():
    persistent = _cache()
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    transport = ShadowWritebackTransport(
        scratch,
        descriptor_slots=1,
        entries_per_descriptor=1,
    )
    transaction = _transaction(staged_page=5, victim_page=1, target=1)
    reservation = transport.try_reserve(
        [transaction],
        layer_name="layer.0",
        persistent_cache=persistent,
    )
    assert reservation is not None
    with pytest.raises(ValueError, match="at least"):
        transport.publish(
            reservation,
            required_fetch_seq=5,
            writeback_seq=4,
        )
    transport.abort(reservation)
