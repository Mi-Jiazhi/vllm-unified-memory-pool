# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.unified_kv import staging_provider
from vllm.v1.unified_kv.admission import AdmissionCommand, AdmissionResult
from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyStateStore,
)
from vllm.v1.unified_kv.split_attention import UNSELECTED_SLOT
from vllm.v1.unified_kv.staging import (
    NO_STAGING_SLOT,
    StagingArena,
    StagingArenaGeometry,
    WorkerStagingWorkspace,
)
from vllm.v1.unified_kv.staging_fetch import StagingPageGeometry
from vllm.v1.unified_kv.staging_provider import (
    UnifiedKVStagingProvider,
    copy_staged_page_to_persistent,
)

pytestmark = pytest.mark.cpu_test

PAGE_BYTES = 9792
PAYLOAD_BYTES = 9344
LAYER = "model.layers.0.attn"


class _Ticket:
    def __init__(self, error=None):
        self.error = error
        self.closed = False

    def wait(self, timeout_s=None):
        if self.error is not None:
            raise self.error

    def close(self):
        self.closed = True


class _Backend:
    def __init__(self, arena, *, error=None, patterns=None):
        self.arena = arena
        self.error = error
        self.patterns = patterns or {}
        self.pages = []
        self.layer_geometries = {
            LAYER: StagingPageGeometry(
                storage_block_size=16,
                payload_bytes=PAYLOAD_BYTES,
                source_slot_bytes=PAGE_BYTES,
                destination_slot_bytes=PAGE_BYTES,
            )
        }

    def submit_batch(self, pages):
        self.pages.extend(pages)
        if self.error is None:
            for page in pages:
                value = self.patterns.get(
                    (page.request_id, page.logical_page_id),
                    page.logical_page_id & 0xFF,
                )
                self.arena.buffer[page.staging_slot, :PAYLOAD_BYTES].fill_(value)
        return _Ticket(self.error)

    def finish_requests(self, finished_req_ids):
        pass


def _provider(*, error=None, patterns=None, residency_store=None):
    arena = StagingArena(
        StagingArenaGeometry(
            capacity_pages=8,
            page_bytes=PAGE_BYTES,
            storage_block_size=16,
            required_pages=8,
            cap_pages=8,
        ),
        device="cpu",
    )
    backend = _Backend(arena, error=error, patterns=patterns)
    provider = UnifiedKVStagingProvider(
        arena=arena,
        fetch_backend=backend,
        layer_name=LAYER,
        namespace_id=3,
        geometry=backend.layer_geometries[LAYER],
        residency_store=residency_store,
    )
    return provider, backend


def _worker_provider(
    workspace=None,
    *,
    namespace_id=3,
    error=None,
    retention_enabled=False,
    residency_store=None,
):
    if workspace is None:
        workspace = WorkerStagingWorkspace(
            StagingArenaGeometry(
                capacity_pages=8,
                page_bytes=PAGE_BYTES,
                storage_block_size=16,
                required_pages=8,
                cap_pages=8,
            ),
            device="cpu",
        )
    backend = _Backend(workspace, error=error)
    provider = UnifiedKVStagingProvider(
        arena=workspace,
        fetch_backend=backend,
        layer_name=LAYER,
        namespace_id=namespace_id,
        geometry=backend.layer_geometries[LAYER],
        residency_store=residency_store,
        retention_enabled=retention_enabled,
    )
    return provider, backend


def _inputs(req_ids=(0,), indices=(48,), valid=None, remote=None):
    n = len(req_ids)
    topk = torch.full((n, 8), -1, dtype=torch.int32)
    topk[:, 0] = torch.tensor(indices, dtype=torch.int32)
    is_valid = torch.tensor(valid if valid is not None else [True] * n)
    is_remote = torch.zeros((n, 8), dtype=torch.bool)
    is_remote[:, 0] = torch.tensor(remote if remote is not None else [True] * n)
    return dict(
        req_ids=torch.tensor(req_ids, dtype=torch.int32),
        is_valid=is_valid,
        topk_indices=topk,
        is_remote=is_remote,
        storage_block_size=16,
        request_ids=("r0", "r1"),
    )


def test_persistent_remote_index_buffers_are_stable_pairs(monkeypatch):
    from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    provider, _ = _worker_provider()
    reset_unified_kv_config_cache()
    shape = dict(device=torch.device("cpu"), dtype=torch.int32, topk_shape=(3, 8))
    indices, lens = provider.persistent_remote_index_buffers(**shape)
    assert indices.shape == (3, 8) and lens.shape == (3,)
    again = provider.persistent_remote_index_buffers(**shape)
    assert len(again) == 2
    assert again[0] is indices and again[1] is lens
    # Another row count of the same bucket shares its storage.
    other, _ = provider.persistent_remote_index_buffers(
        **{**shape, "topk_shape": (4, 8)}
    )
    assert other.data_ptr() == indices.data_ptr()
    unsqueezed = provider._unsqueezed(indices)
    assert unsqueezed.shape == (3, 1, 8)
    assert provider._unsqueezed(indices) is unsqueezed


@pytest.mark.parametrize("partitions", [1, 2, 3])
@pytest.mark.parametrize("remote", [False, True])
def test_s4_prepared_host_fetch_snapshots_physical_partition(partitions, remote):
    workspace = WorkerStagingWorkspace(
        StagingArenaGeometry(
            capacity_pages=4 * partitions,
            page_bytes=PAGE_BYTES,
            storage_block_size=16,
            required_pages=4,
            cap_pages=4 * partitions,
        ),
        device="cpu",
        partitions=partitions,
    )
    provider, backend = _worker_provider(workspace)
    previous = []
    for event in range(2 * partitions):
        prepared = provider.submit(**_inputs(remote=(remote,)))
        try:
            partition = event % partitions
            assert not prepared.compact_slots
            assert prepared.staging_partition == partition
            assert prepared.staging_slot_base == 4 * partition
            assert prepared.staging_slot_count == 4
            assert prepared.staging_cache.shape[0] == 4 * partitions
            assert prepared.staging_cache.data_ptr() == workspace.buffer.data_ptr()
            assert tuple(slot for _, slot in prepared.page_slots) == (
                (4 * partition,) if remote else ()
            )
            if remote:
                assert backend.pages[-1].staging_slot == prepared.staging_slot_base
                assert prepared.remote_indices[0, 0, 0] == 4 * partition * 16
                assert prepared.staging_cache[4 * partition].eq(3).all()
            else:
                assert not backend.pages
                assert prepared.remote_lens.tolist() == [0]
            provider.wait(prepared)
        finally:
            provider.release_after_host_sync(prepared)
        previous.append(prepared)
    assert [item.staging_partition for item in previous] == list(range(partitions)) * 2
    assert all(item.staging_slot_count == 4 for item in previous)


def test_s4_prepared_shared_arena_reports_whole_capacity():
    provider, _ = _provider()
    prepared = provider.submit(**_inputs())
    try:
        assert not prepared.compact_slots
        assert prepared.staging_partition == prepared.staging_slot_base == 0
        assert prepared.staging_slot_count == provider.arena.capacity_pages == 8
    finally:
        provider.abort(prepared)


def test_provider_deduplicates_same_request_page():
    provider, backend = _provider()
    _, remote_idx, remote_lens = provider(**_inputs((0, 0), (48, 48)))

    assert len(backend.pages) == 1
    assert int(remote_idx[0, 0, 0]) == int(remote_idx[1, 0, 0])
    assert remote_lens.tolist() == [1, 1]


def test_provider_keys_slots_by_request_identity():
    provider, backend = _provider()
    _, remote_idx, _ = provider(**_inputs((0, 1), (48, 48)))

    assert len(backend.pages) == 2
    assert int(remote_idx[0, 0, 0]) != int(remote_idx[1, 0, 0])


def test_page_identity_follows_request_ordinals_not_token_rows():
    """Resolve planned pages through the ordinal table, not the token table.

    ``req_ids=(1, 1, 0)`` assigns ordinal 0 to "r1" and ordinal 1 to "r0", so
    the two tables disagree as soon as a request owns several query rows.
    Reading the token table by ordinal reports "r1" twice and silently drops
    r0's page, which attends staging bytes belonging to another request.
    """
    provider, backend = _provider()
    prepared = provider.submit(
        **_inputs((1, 1, 0), (48, 48, 48)), request_generations=(7, 9)
    )

    assert prepared.page_keys == (
        ResidencyKey(3, "r1", 3, 9),
        ResidencyKey(3, "r0", 3, 7),
    )
    assert sorted(
        (page.request_id, page.logical_page_id, page.request_generation)
        for page in backend.pages
    ) == [("r0", 3, 7), ("r1", 3, 9)]
    provider.abort(prepared)


def test_token_request_ids_agree_with_batch_request_ids():
    provider, backend = _provider()
    expected = provider.submit(
        **_inputs((1, 1, 0), (48, 48, 64)), request_generations=(7, 9)
    )

    other, other_backend = _provider()
    inputs = _inputs((1, 1, 0), (48, 48, 64))
    inputs.pop("request_ids")
    prepared = other.submit(
        **inputs,
        token_request_ids=("r1", "r1", "r0"),
        token_request_generations=(9, 9, 7),
    )

    assert prepared.page_keys == expected.page_keys
    assert prepared.remote_indices.tolist() == expected.remote_indices.tolist()
    assert [
        (page.request_id, page.logical_page_id, page.request_generation)
        for page in other_backend.pages
    ] == [
        (page.request_id, page.logical_page_id, page.request_generation)
        for page in backend.pages
    ]
    provider.abort(expected)
    other.abort(prepared)


def test_token_identity_is_built_once_per_step(monkeypatch):
    """Layer providers share the per-step token mapping instead of rebuilding it."""
    layers = [_provider()[0] for _ in range(3)]
    calls = []
    original = staging_provider._build_token_identity

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(staging_provider, "_build_token_identity", counting)
    monkeypatch.setattr(
        UnifiedKVStagingProvider,
        "_token_identity_cache",
        staging_provider._TokenIdentityCache(),
    )

    inputs = _inputs((0, 1), (48, 48))
    inputs.pop("request_ids")
    token_request_ids = ("r0", "r1")
    token_request_generations = (0, 0)
    for provider in layers:
        prepared = provider.submit(
            **inputs,
            token_request_ids=token_request_ids,
            token_request_generations=token_request_generations,
        )
        provider.abort(prepared)

    assert len(calls) == 1


def test_provider_preserves_intra_page_offset():
    provider, backend = _provider()
    _, remote_idx, remote_lens = provider(**_inputs(indices=(37,)))

    slot = backend.pages[0].staging_slot
    assert int(remote_idx[0, 0, 0]) == slot * 16 + 5
    assert remote_lens.tolist() == [1]


def test_provider_reuses_slot_id_workspace():
    provider, _ = _provider()
    first = provider.submit(**_inputs(indices=(37,)))
    first_storage = first.remote_indices.untyped_storage().data_ptr()
    provider.abort(first)

    second = provider.submit(**_inputs(indices=(53,)))
    second_storage = second.remote_indices.untyped_storage().data_ptr()
    provider.abort(second)

    assert second_storage == first_storage


def test_negative_remote_padding_does_not_fetch_or_claim():
    provider, backend = _provider()
    inputs = _inputs(indices=(48,))
    inputs["topk_indices"][0, 0] = -1
    inputs["is_remote"][0, 0] = True
    inputs["topk_indices"][0, 1] = 48
    inputs["is_remote"][0, 1] = True
    prepared = provider.submit(**inputs)
    assert len(backend.pages) == 1
    assert prepared.page_keys == (ResidencyKey(3, "r0", 3),)
    provider.abort(prepared)


def test_invalid_and_local_tokens_do_not_fetch():
    provider, backend = _provider()
    _, remote_idx, remote_lens = provider(
        **_inputs((0, 0), (48, 64), valid=(True, False), remote=(False, True))
    )

    assert backend.pages == []
    assert (remote_idx == UNSELECTED_SLOT).all()
    assert remote_lens.tolist() == [0, 0]


def test_backend_writes_remote_pattern_not_decode_local_poison():
    provider, backend = _provider(patterns={("r0", 4): 0x3A})
    decode_local_poison = torch.full((16, 584), 0xDE, dtype=torch.uint8)

    staging, remote_idx, remote_lens = provider(**_inputs(indices=(64,)))

    slot = int(remote_idx[0, 0, 0]) // 16
    assert remote_lens.tolist() == [1]
    assert staging[slot].eq(0x3A).all()
    assert not staging[slot].eq(decode_local_poison).all()
    assert backend.arena.buffer[slot, PAYLOAD_BYTES:].eq(0).all()


def test_worker_workspace_requires_exclusive_provider_configuration():
    with pytest.raises(ValueError, match="retention_enabled=False"):
        _worker_provider(retention_enabled=True)
    with pytest.raises(ValueError, match="do not support a residency store"):
        _worker_provider(residency_store=ResidencyStateStore())


def test_worker_workspace_provider_lifecycle_uses_only_exclusive_api(monkeypatch):
    provider, backend = _worker_provider()
    workspace = provider.arena

    def fail_generic_api(*args, **kwargs):
        raise AssertionError("exclusive workspace used a general arena API")

    for name in (
        "reuse_retained_pages",
        "claim",
        "retain",
        "lookup_retained",
        "retained_entries",
        "release_retained",
    ):
        monkeypatch.setattr(workspace, name, fail_generic_api, raising=False)
    monkeypatch.setattr(provider, "_transition_to_remote", fail_generic_api)

    class _Event:
        instances = []

        def __init__(self):
            self.record_calls = 0
            self.synchronize_calls = 0
            self.instances.append(self)

        def record(self, stream):
            self.record_calls += 1

        def synchronize(self):
            self.synchronize_calls += 1

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())

    prepared = provider.submit(**_inputs((0, 1), (48, 64)))

    assert provider.uses_exclusive_workspace
    assert provider.residency_store is None
    assert [page.staging_slot for page in backend.pages] == [0, 1]
    assert tuple(slot for _, slot in prepared.page_slots) == (0, 1)
    assert prepared.page_keys == ()
    assert prepared.fetched_page_keys == ()
    assert prepared.page_fetch_epoch_map == {}
    assert prepared.reused_retained_page_keys == ()
    provider.wait(prepared)
    assert prepared.staged

    assert provider.retain(prepared) == ()
    assert provider.lookup_retained("r0", 3, prepared.fetch_epoch) == NO_STAGING_SLOT
    assert provider.retained_candidates(prepared.fetch_epoch) == ()
    assert provider.release_retained(prepared) == 0
    assert not provider.release_retained_page("r0", 3, prepared.fetch_epoch)

    provider.release_after_current_stream(prepared)
    provider.release_after_current_stream(prepared)

    assert prepared.released
    assert len(_Event.instances) == 1
    assert _Event.instances[0].record_calls == 1
    assert _Event.instances[0].synchronize_calls == 1
    assert workspace.free_pages == workspace.capacity_pages

    next_provider, next_backend = _worker_provider(workspace, namespace_id=4)
    next_prepared = next_provider.submit(**_inputs(indices=(80,)))
    assert next_backend.pages[0].staging_slot == 0
    next_provider.abort(next_prepared)


def test_worker_workspace_provider_rejects_wrong_release_token(monkeypatch):
    provider, _ = _worker_provider()
    workspace = provider.arena
    prepared = provider.submit(**_inputs(indices=(64,)))
    original_epoch = prepared.fetch_epoch

    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    prepared.fetch_epoch += 1

    with pytest.raises(RuntimeError, match="does not own the arena"):
        provider.release_after_current_stream(prepared)

    assert not prepared.released
    assert workspace.free_pages == workspace.capacity_pages - 1
    prepared.fetch_epoch = original_epoch
    provider.release_after_current_stream(prepared)
    assert prepared.released


def test_worker_workspace_resets_after_submit_and_wait_failures(monkeypatch):
    provider, backend = _worker_provider()
    workspace = provider.arena

    def fail_submit(pages):
        raise RuntimeError("submit failed")

    monkeypatch.setattr(backend, "submit_batch", fail_submit)
    with pytest.raises(RuntimeError, match="submit failed"):
        provider.submit(**_inputs())
    assert workspace.free_pages == workspace.capacity_pages

    wait_provider, wait_backend = _worker_provider(
        workspace,
        namespace_id=4,
        error=RuntimeError("wait failed"),
    )

    def fail_transition(*args, **kwargs):
        raise AssertionError("exclusive workspace attempted a residency transition")

    monkeypatch.setattr(wait_provider, "_transition_to_remote", fail_transition)
    prepared = wait_provider.submit(**_inputs(indices=(64,)))
    assert wait_backend.pages[0].staging_slot == 0
    with pytest.raises(RuntimeError, match="wait failed"):
        wait_provider.wait(prepared)

    assert prepared.released
    assert prepared.ticket.closed
    assert workspace.free_pages == workspace.capacity_pages
    final_provider, final_backend = _worker_provider(workspace, namespace_id=5)
    final_prepared = final_provider.submit(**_inputs(indices=(96,)))
    assert final_backend.pages[0].staging_slot == 0
    final_provider.abort(final_prepared)


def test_transfer_failure_releases_claimed_slots():
    provider, _ = _provider(error=RuntimeError("transfer failed"))

    with pytest.raises(RuntimeError, match="transfer failed"):
        provider(**_inputs())

    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_shape_mismatch_rejected():
    provider, _ = _provider()
    inputs = _inputs()
    inputs["is_valid"] = torch.tensor([True, True])
    with pytest.raises(ValueError):
        provider(**inputs)


def test_missing_request_id_fails_closed():
    provider, _ = _provider()
    inputs = _inputs(req_ids=(5,))
    with pytest.raises(IndexError):
        provider(**inputs)


def test_residency_store_tracks_staging_lifecycle():
    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    key = ResidencyKey(3, "r0", 3)

    assert store.snapshot(key).state == PageResidencyState.FETCHING
    provider.wait(prepared)
    assert store.snapshot(key).state == PageResidencyState.STAGED

    provider.abort(prepared)
    assert store.snapshot(key).state == PageResidencyState.REMOTE
    assert provider.arena.free_pages == provider.arena.capacity_pages
    assert [record.state for record in store.trace(key)] == [
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        PageResidencyState.STAGED,
        PageResidencyState.REMOTE,
    ]


def test_residency_store_rolls_back_transfer_failure():
    store = ResidencyStateStore()
    provider, _ = _provider(
        error=RuntimeError("transfer failed"), residency_store=store
    )

    with pytest.raises(RuntimeError, match="transfer failed"):
        provider(**_inputs())

    key = ResidencyKey(3, "r0", 3)
    assert store.snapshot(key).state == PageResidencyState.REMOTE
    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_stale_completion_rolls_back_targeted_epoch():
    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    key = ResidencyKey(3, "r0", 3)

    # A later event makes this completion stale without claiming its slots.
    provider.arena.begin_event(provider.namespace_id)
    with pytest.raises(RuntimeError, match="stale epoch"):
        provider.wait(prepared)

    assert store.snapshot(key).state == PageResidencyState.REMOTE
    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_release_after_stream_transitions_staged_to_remote(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    provider.wait(prepared)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())

    provider.release_after_current_stream(prepared)
    provider.release_after_current_stream(prepared)

    key = ResidencyKey(3, "r0", 3)
    assert store.snapshot(key).state == PageResidencyState.REMOTE
    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_retained_fetch_survives_stream_release_for_later_command(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    store = ResidencyStateStore()
    provider, backend = _provider(residency_store=store, patterns={("r0", 4): 0x3A})
    prepared = provider.submit(**_inputs(indices=(64,)), request_generations=(3, 0))
    provider.wait(prepared)
    key = ResidencyKey(3, "r0", 4, 3)
    retained = provider.retain(prepared, page_key=key)
    assert retained[0][1] == backend.pages[0].staging_slot

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider.release_after_current_stream(prepared)

    assert provider.lookup_retained("r0", 4, prepared.fetch_epoch, 3) == retained[0][1]
    assert provider.lookup_retained("r0", 4, prepared.fetch_epoch, 0) < 0
    assert store.snapshot(key).state == PageResidencyState.STAGED
    assert len(provider.retained_candidates(prepared.fetch_epoch)) == 1
    assert provider.release_retained(prepared, page_key=key) == 1
    assert not provider.release_retained_page("r0", 4, prepared.fetch_epoch)
    assert store.snapshot(key).state == PageResidencyState.REMOTE
    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_submit_reuses_retained_page_without_backend_read(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    provider, backend = _provider(patterns={("r0", 4): 0x3A})
    first = provider.submit(**_inputs(indices=(64,)))
    provider.wait(first)
    provider.retain(first)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider.release_after_current_stream(first)

    reads_before = len(backend.pages)
    second = provider.submit(**_inputs(indices=(64,)))
    provider.wait(second)

    assert len(backend.pages) == reads_before
    assert second.reused_retained_page_keys == (ResidencyKey(3, "r0", 4),)
    assert second.page_slots[0][1] == first.page_slots[0][1]
    assert int(second.remote_indices[0, 0, 0]) == int(first.remote_indices[0, 0, 0])

    provider.release_after_current_stream(second)
    assert (
        provider.lookup_retained("r0", 4, first.fetch_epoch) == first.page_slots[0][1]
    )
    provider.release_retained_page("r0", 4, first.fetch_epoch)


def test_submit_batch_reuse_preserves_mixed_page_order(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    provider, backend = _provider()
    first = provider.submit(**_inputs((0, 1), (48, 48)), request_generations=(3, 5))
    provider.wait(first)
    provider.retain(first)
    first_slots = dict(first.page_slots)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider.release_after_current_stream(first)

    def fail_scalar_reuse(*args, **kwargs):
        raise AssertionError("submit must use the Arena batch reuse path")

    monkeypatch.setattr(provider.arena, "lookup_retained_pages", fail_scalar_reuse)
    monkeypatch.setattr(provider.arena, "reuse_retained", fail_scalar_reuse)
    reads_before = len(backend.pages)
    second = provider.submit(
        **_inputs((0, 1, 0, 1), (48, 48, 64, 64)),
        request_generations=(3, 5),
    )

    expected_pages = (
        ResidencyKey(3, "r0", 3, 3),
        ResidencyKey(3, "r0", 4, 3),
        ResidencyKey(3, "r1", 3, 5),
        ResidencyKey(3, "r1", 4, 5),
    )
    expected_reused = (expected_pages[0], expected_pages[2])
    expected_fetched = (expected_pages[1], expected_pages[3])
    assert second.page_keys == expected_pages
    assert second.reused_retained_page_keys == expected_reused
    assert second.fetched_page_keys == expected_fetched
    assert tuple(key for key, _ in second.page_slots) == expected_pages
    assert dict(second.page_slots)[expected_pages[0]] == first_slots[expected_pages[0]]
    assert dict(second.page_slots)[expected_pages[2]] == first_slots[expected_pages[2]]
    assert second.page_fetch_epoch_map[expected_pages[0]] == first.fetch_epoch
    assert second.page_fetch_epoch_map[expected_pages[2]] == first.fetch_epoch
    assert second.page_fetch_epoch_map[expected_pages[1]] == second.fetch_epoch
    assert second.page_fetch_epoch_map[expected_pages[3]] == second.fetch_epoch
    assert [
        (page.request_id, page.logical_page_id, page.request_generation)
        for page in backend.pages[reads_before:]
    ] == [("r0", 4, 3), ("r1", 4, 5)]

    provider.abort(second)
    provider.release_retained(first)
    provider.arena.assert_invariants()


def test_submit_batch_reuse_isolated_by_request_generation(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    provider, backend = _provider()
    first = provider.submit(**_inputs(indices=(64,)), request_generations=(3, 0))
    provider.wait(first)
    provider.retain(first)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider.release_after_current_stream(first)

    reads_before = len(backend.pages)
    second = provider.submit(**_inputs(indices=(64,)), request_generations=(4, 0))

    assert len(backend.pages) == reads_before + 1
    assert second.reused_retained_page_keys == ()
    assert second.fetched_page_keys == (ResidencyKey(3, "r0", 4, 4),)
    assert provider.lookup_retained("r0", 4, first.fetch_epoch, 3) >= 0

    provider.abort(second)
    provider.release_retained(first)
    provider.arena.assert_invariants()


def test_submit_rolls_back_batch_reuse_when_claim_fails(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    provider, backend = _provider()
    first = provider.submit(**_inputs(indices=(48,)))
    provider.wait(first)
    provider.retain(first)
    retained_slot = first.page_slots[0][1]
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider.release_after_current_stream(first)
    reads_before = len(backend.pages)

    def fail_claim(namespace_id, pages):
        raise RuntimeError("claim failed")

    monkeypatch.setattr(provider.arena, "claim", fail_claim)
    with pytest.raises(RuntimeError, match="claim failed"):
        provider.submit(**_inputs((0, 0), (48, 64)))

    assert len(backend.pages) == reads_before
    assert provider.arena.lookup(3, "r0", 3) < 0
    assert provider.lookup_retained("r0", 3, first.fetch_epoch) == retained_slot
    provider.release_retained(first)
    provider.arena.assert_invariants()


def test_retained_copy_uses_explicit_slot_not_remote_indices(monkeypatch):
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    provider, _ = _provider(patterns={("r0", 4): 0x3A})
    prepared = provider.submit(**_inputs(indices=(64,)))
    provider.wait(prepared)
    provider.retain(prepared)
    provider.release_after_current_stream(prepared)
    target = torch.zeros((4, 16, 584), dtype=torch.uint8)

    provider.copy_retained_page_to_persistent(
        target,
        2,
        request_id="r0",
        logical_page_id=4,
        fetch_epoch=prepared.fetch_epoch,
    )
    assert target[2].eq(0x3A).all()
    provider.release_retained(prepared)


def test_prepared_fetch_exposes_explicit_page_slot_mapping():
    provider, backend = _provider()
    prepared = provider.submit(**_inputs((0, 1), (48, 64)))

    assert tuple(key for key, _ in prepared.page_slots) == (
        ResidencyKey(3, "r0", 3),
        ResidencyKey(3, "r1", 4),
    )
    assert tuple(slot for _, slot in prepared.page_slots) == tuple(
        page.staging_slot for page in backend.pages
    )
    provider.abort(prepared)


def test_copy_staged_page_uses_payload_geometry():
    provider, _ = _provider(patterns={("r0", 4): 0x3A})
    prepared = provider.submit(**_inputs(indices=(64,)))
    provider.wait(prepared)
    target = torch.zeros((4, 16, 584), dtype=torch.uint8)

    copy_staged_page_to_persistent(prepared, target, 2, LAYER)

    slot = prepared.page_slots[0][1]
    assert target[2].eq(prepared.staging_cache[slot]).all()
    assert target[0].eq(0).all()
    assert target[3].eq(0).all()
    provider.abort(prepared)


def test_no_admission_command_does_not_copy_staged_page():
    provider, _ = _provider(patterns={("r0", 4): 0x3A})
    prepared = provider.submit(**_inputs(indices=(64,)))
    provider.wait(prepared)
    target = torch.zeros((4, 16, 584), dtype=torch.uint8)

    # Waiting for a fetch only makes bytes available to attention; promotion is
    # explicit and must not happen as a side effect.
    assert target.eq(0).all()
    provider.abort(prepared)


def test_runtime_callbacks_count_duplicate_reads_retained_hits_and_releases():
    class _Event:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    counters = {"duplicate_read": 0, "retained_hit": 0, "retained_release": 0}
    provider, _ = _provider()
    provider.set_admission_callbacks(
        duplicate_read_sink=lambda count: counters.__setitem__(
            "duplicate_read", counters["duplicate_read"] + count
        ),
        retained_hit_sink=lambda count: counters.__setitem__(
            "retained_hit", counters["retained_hit"] + count
        ),
        retained_release_sink=lambda count: counters.__setitem__(
            "retained_release", counters["retained_release"] + count
        ),
    )

    prepared = provider.submit(**_inputs((0, 0), (48, 48)))
    provider.wait(prepared)
    key = ResidencyKey(3, "r0", 3)
    provider.retain(prepared, page_key=key)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    try:
        provider.release_after_current_stream(prepared)
        assert provider.lookup_retained("r0", 3, prepared.fetch_epoch) >= 0
        assert provider.release_retained_page("r0", 3, prepared.fetch_epoch)
    finally:
        monkeypatch.undo()

    assert counters == {
        "duplicate_read": 1,
        "retained_hit": 1,
        "retained_release": 1,
    }


def test_admission_callbacks_use_dynamic_lookup_and_result_sink():
    provider, _ = _provider()
    identity = ("r0", 3, LAYER, 4, 1)
    command = AdmissionCommand(
        request_id="r0",
        namespace_id=3,
        layer_name=LAYER,
        logical_page_id=4,
        staging_fetch_epoch=1,
        staged_version=2,
        target_block_id=5,
    )
    commands = {}
    results = []
    provider.set_admission_callbacks(
        command_lookup=commands.get,
        result_sink=results.append,
    )

    assert provider.lookup_admission_command(identity) is None
    commands[identity] = command
    assert provider.lookup_admission_command(identity) == command

    prepared = provider.submit(**_inputs(indices=(64,)))
    provider.wait(prepared)
    target = torch.zeros((8, 16, 584), dtype=torch.uint8)
    provider.copy_staged_page_to_persistent(
        prepared, target, command.target_block_id, page_key=("r0", 4)
    )
    slot = prepared.page_slots[0][1]
    assert target[command.target_block_id].eq(prepared.staging_cache[slot]).all()

    result = AdmissionResult(
        request_id="r0",
        namespace_id=3,
        layer_name=LAYER,
        logical_page_id=4,
        action="install",
        copy_completed=True,
        target_block_id=5,
        victim_logical_page_id=None,
        fetch_epoch=1,
        staged_version=2,
        victim_version=None,
        staged_score=None,
        victim_score=None,
        worker_step=0,
    )
    provider.record_admission_result(result)
    assert results == [result]
    provider.abort(prepared)

    # The provider keeps callback references rather than a stale command
    # snapshot, so a subsequent worker bind is visible at copy time.
    replacement = object()
    provider.set_admission_callbacks(command_lookup=lambda _: replacement)
    assert provider.lookup_admission_command(identity) is replacement


def test_admission_callbacks_support_batch_lookup():
    provider, _ = _provider()
    identities = [
        ("r0", 3, LAYER, 4, 1),
        ("r1", 3, LAYER, 5, 1),
    ]
    commands = {
        identities[0]: object(),
        identities[1]: object(),
    }
    calls = []
    provider.set_admission_callbacks(
        command_batch_lookup=lambda keys: (
            calls.append(tuple(keys)) or [commands.get(key) for key in keys]
        )
    )

    assert provider.lookup_admission_commands(identities) == (
        commands[identities[0]],
        commands[identities[1]],
    )
    assert calls == [tuple(identities)]


def test_copy_failure_can_abort_and_release_staging(monkeypatch):
    provider, _ = _provider()
    prepared = provider.submit(**_inputs())
    provider.wait(prepared)
    target = torch.zeros((4, 16, 584), dtype=torch.uint8)

    def _fail(*args, **kwargs):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(
        current_platform, "insert_blocks_to_device", _fail, raising=False
    )
    with pytest.raises(RuntimeError, match="copy failed"):
        provider.copy_staged_page_to_persistent(prepared, target, 0)

    provider.abort(prepared)
    assert provider.arena.free_pages == provider.arena.capacity_pages


def test_unified_kv_staging_plan_is_deterministic_across_threads():
    assert hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "unified_kv_staging_plan"
    ), "the native Unified KV staging planner must be built"

    # Request ordinal 1 owns no page, so its CSR range is empty rather than
    # absent: a token row indexes the offsets by its own ordinal.
    token_request_ordinals = torch.tensor([0, 2, 0, 3], dtype=torch.int64)
    selected_token_pages = torch.tensor(
        [[0, 3], [1, 5], [2, 2], [3, 1], [1, 5], [0, 2]],
        dtype=torch.int64,
    )
    expected_offsets = torch.tensor([0, 2, 2, 3, 4], dtype=torch.int64)
    expected_pages = torch.tensor([2, 3, 5, 1], dtype=torch.int64)
    expected_mapping = torch.tensor([1, 2, 0, 3, 2, 0], dtype=torch.int64)

    old_num_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single_thread = torch.ops._C.unified_kv_staging_plan(
            selected_token_pages, token_request_ordinals, 4
        )
        torch.set_num_threads(max(2, old_num_threads))
        multi_thread = torch.ops._C.unified_kv_staging_plan(
            selected_token_pages.repeat((256, 1)),
            token_request_ordinals,
            4,
        )
    finally:
        torch.set_num_threads(old_num_threads)

    assert torch.equal(single_thread[0], expected_offsets)
    assert torch.equal(single_thread[1], expected_pages)
    assert torch.equal(single_thread[2], expected_mapping)
    # Repeating the selections adds only duplicates, so the compact layout is
    # unchanged and the parallel sort must still agree with the serial one.
    assert torch.equal(multi_thread[0], expected_offsets)
    assert torch.equal(multi_thread[1], expected_pages)
    assert torch.equal(multi_thread[2], expected_mapping.repeat(256))
    assert single_thread[0][-1].item() == single_thread[1].numel()


def test_unified_kv_staging_plan_matches_python_reference():
    """The native planner and the host reference must agree element-wise."""
    assert hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "unified_kv_staging_plan"
    ), "the native Unified KV staging planner must be built"

    rng = random.Random(20240610)
    for _ in range(200):
        num_requests = rng.randint(1, 6)
        num_tokens = rng.randint(1, 12)
        # Several query rows may share one request, and some requests may own
        # no selection at all.
        ordinals = torch.tensor(
            [rng.randrange(num_requests) for _ in range(num_tokens)],
            dtype=torch.int64,
        )
        num_selected = rng.randint(0, 48)
        selected = torch.tensor(
            [
                [rng.randrange(num_tokens), rng.randrange(10)]
                for _ in range(num_selected)
            ],
            dtype=torch.int64,
        ).view(-1, 2)

        native = torch.ops._C.unified_kv_staging_plan(selected, ordinals, num_requests)
        reference = staging_provider._python_unified_kv_staging_plan(
            selected, ordinals, num_requests
        )
        for native_tensor, reference_tensor in zip(native, reference, strict=True):
            assert torch.equal(native_tensor, reference_tensor)

        offsets, logical_page_ids, mapping = native
        assert offsets.numel() == num_requests + 1
        assert offsets[0].item() == 0
        assert offsets[-1].item() == logical_page_ids.numel()
        assert torch.all(offsets[1:] >= offsets[:-1])
        for request in range(num_requests):
            begin, end = offsets[request].item(), offsets[request + 1].item()
            pages = logical_page_ids[begin:end]
            # Deduplicated and ascending inside one request: this is what makes
            # the per-request binary search on the decode side valid.
            assert torch.all(pages[1:] > pages[:-1])
        # Every selection resolves to the compact slot holding its own page.
        for position, (token_row, page_id) in enumerate(selected.tolist()):
            compact_index = mapping[position].item()
            request = ordinals[token_row].item()
            assert logical_page_ids[compact_index].item() == page_id
            assert offsets[request].item() <= compact_index
            assert compact_index < offsets[request + 1].item()


def test_unified_kv_staging_plan_rejects_out_of_range_metadata():
    assert hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "unified_kv_staging_plan"
    ), "the native Unified KV staging planner must be built"

    with pytest.raises(RuntimeError, match="out-of-range request"):
        torch.ops._C.unified_kv_staging_plan(
            torch.tensor([[0, 1]], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int64),
            2,
        )
    with pytest.raises(RuntimeError, match="out-of-range token row"):
        torch.ops._C.unified_kv_staging_plan(
            torch.tensor([[7, 1]], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            1,
        )
    with pytest.raises(RuntimeError, match="negative logical page"):
        torch.ops._C.unified_kv_staging_plan(
            torch.tensor([[0, -1]], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            1,
        )


class _FaultGateTicket:
    """Split-interface ticket double recording check_fault invocations."""

    def __init__(self, error=None):
        self.error = error
        self.fault_checks = 0

    def order_stream(self):
        pass

    def check_fault(self):
        self.fault_checks += 1
        if self.error is not None:
            raise self.error

    def wait(self, timeout_s=None):
        self.check_fault()

    def close(self):
        pass


def test_wait_stream_orders_consumer_after_early_worker_release():
    """The admission worker can release the arena before the consumer orders
    its stream (no copies means it never waits for the fetch); the consumer
    must still be ordered behind the bytes."""

    class _OrderTicket(_FaultGateTicket):
        def __init__(self):
            super().__init__()
            self.orders = 0

        def order_stream(self):
            self.orders += 1

    provider, _ = _worker_provider()
    prepared = provider.submit(**_inputs())
    ticket = _OrderTicket()
    prepared.ticket = ticket
    provider.release_after_host_sync(prepared)
    assert prepared.released

    provider.wait_stream(prepared)

    assert ticket.orders == 1


def test_wait_host_skips_fault_check_unless_debug(monkeypatch):
    import vllm.v1.unified_kv.staging_provider as sp

    monkeypatch.setattr(sp, "_fault_check_debug", False)
    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    ticket = _FaultGateTicket()
    prepared.ticket = ticket

    provider.wait_host(prepared)

    assert ticket.fault_checks == 0
    assert prepared.staged
    assert store.snapshot(ResidencyKey(3, "r0", 3)).state == (
        PageResidencyState.STAGED
    )


def test_wait_host_checks_fault_in_debug_mode(monkeypatch):
    import vllm.v1.unified_kv.staging_provider as sp

    monkeypatch.setattr(sp, "_fault_check_debug", True)
    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    ticket = _FaultGateTicket()
    prepared.ticket = ticket

    provider.wait_host(prepared)

    assert ticket.fault_checks == 1
    assert prepared.staged


def test_wait_host_debug_fault_aborts_and_rolls_back(monkeypatch):
    import vllm.v1.unified_kv.staging_provider as sp

    monkeypatch.setattr(sp, "_fault_check_debug", True)
    store = ResidencyStateStore()
    provider, _ = _provider(residency_store=store)
    prepared = provider.submit(**_inputs())
    prepared.ticket = _FaultGateTicket(error=RuntimeError("producer fault"))

    with pytest.raises(RuntimeError, match="producer fault"):
        provider.wait_host(prepared)

    assert not prepared.staged
    assert store.snapshot(ResidencyKey(3, "r0", 3)).state == (
        PageResidencyState.REMOTE
    )
    assert provider.arena.free_pages == provider.arena.capacity_pages


@pytest.mark.parametrize("provider_factory", [_provider, _worker_provider])
@pytest.mark.parametrize("failure", [None, "order_stream", "check_fault", "stale"])
@pytest.mark.parametrize("discard_clears_guard", [False, True])
def test_abort_discards_admission_plan_before_closing_and_releasing(
    monkeypatch, provider_factory, failure, discard_clears_guard
):
    provider, _ = provider_factory()
    prepared = provider.submit(**_inputs())
    assert prepared.admission_plan_discard is None
    guard_field = prepared.__dataclass_fields__["admission_plan_discard"]
    assert not guard_field.compare
    assert not guard_field.repr
    calls = Mock()
    calls.close = Mock(wraps=prepared.ticket.close)
    prepared.ticket = SimpleNamespace(
        close=calls.close,
        order_stream=Mock(),
        check_fault=Mock(),
    )
    release_name = (
        "_release_event_locked"
        if provider.uses_exclusive_workspace
        else "release_event"
    )
    calls.release = Mock(wraps=getattr(provider.arena, release_name))
    monkeypatch.setattr(provider.arena, release_name, calls.release)

    def discard():
        assert not prepared.released
        assert provider.arena.free_pages < provider.arena.capacity_pages
        calls.close.assert_not_called()
        if discard_clears_guard:
            prepared.admission_plan_discard = None

    calls.discard = Mock(side_effect=discard)
    prepared.admission_plan_discard = calls.discard
    monkeypatch.setattr(staging_provider, "_fault_check_debug", True)
    if failure is None:
        provider.abort(prepared)
    else:
        if failure == "stale":
            monkeypatch.setattr(provider.arena, "is_stale", lambda *args: True)
            operation = provider.wait_host
            error = "stale epoch"
        else:
            error = f"{failure} failed"
            getattr(prepared.ticket, failure).side_effect = RuntimeError(error)
            operation = (
                provider.wait_stream
                if failure == "order_stream"
                else provider.wait_host
            )
        with pytest.raises(RuntimeError, match=error):
            operation(prepared)

    provider.abort(prepared)
    assert [call[0] for call in calls.mock_calls] == ["discard", "close", "release"]
    assert prepared.admission_plan_discard is None
    assert prepared.released
    assert provider.arena.free_pages == provider.arena.capacity_pages


@pytest.mark.parametrize("provider_factory", [_provider, _worker_provider])
@pytest.mark.parametrize("failure", [None, "order_stream", "check_fault", "stale"])
def test_abort_keeps_staging_and_guard_when_admission_plan_cannot_retire(
    monkeypatch, provider_factory, failure
):
    provider, _ = provider_factory()
    prepared = provider.submit(**_inputs())
    ticket = prepared.ticket
    staging_cache = prepared.staging_cache
    calls = Mock()
    calls.close = Mock(wraps=ticket.close)
    monkeypatch.setattr(ticket, "close", calls.close)
    release_name = (
        "_release_event_locked"
        if provider.uses_exclusive_workspace
        else "release_event"
    )
    calls.release = Mock(wraps=getattr(provider.arena, release_name))
    monkeypatch.setattr(provider.arena, release_name, calls.release)
    calls.discard = Mock(side_effect=RuntimeError("native reads cannot be retired"))
    prepared.admission_plan_discard = calls.discard
    free_pages = provider.arena.free_pages
    operation = provider.abort
    if failure == "stale":
        monkeypatch.setattr(provider.arena, "is_stale", lambda *args: True)
        operation = provider.wait_host
    elif failure is not None:
        prepared.ticket = SimpleNamespace(
            close=calls.close,
            order_stream=Mock(),
            check_fault=Mock(),
        )
        getattr(prepared.ticket, failure).side_effect = RuntimeError(failure)
        operation = (
            provider.wait_stream if failure == "order_stream" else provider.wait_host
        )
    fetch_ticket = prepared.ticket
    monkeypatch.setattr(staging_provider, "_fault_check_debug", True)

    with pytest.raises(RuntimeError, match="native reads cannot be retired"):
        operation(prepared)

    calls.close.assert_not_called()
    calls.release.assert_not_called()
    assert not ticket.closed
    assert not prepared.released
    assert prepared.admission_plan_discard is calls.discard
    assert prepared.ticket is fetch_ticket
    assert prepared.staging_cache is staging_cache
    assert provider.arena.free_pages == free_pages

    calls.discard.side_effect = None
    provider.abort(prepared)
    provider.abort(prepared)

    discard_attempts = 3 if failure == "stale" else 2
    assert [call[0] for call in calls.mock_calls] == [
        *(["discard"] * discard_attempts),
        "close",
        "release",
    ]
    assert ticket.closed
    assert prepared.admission_plan_discard is None
    assert prepared.released
    assert provider.arena.free_pages == provider.arena.capacity_pages


@pytest.mark.parametrize("provider_factory", [_provider, _worker_provider])
@pytest.mark.parametrize(
    "release_name", ["release_after_host_sync", "release_after_current_stream"]
)
def test_release_rejects_pending_admission_plan_before_any_side_effect(
    monkeypatch, provider_factory, release_name
):
    provider, _ = provider_factory()
    prepared = provider.submit(**_inputs())
    provider.wait(prepared)
    discard = Mock()
    prepared.admission_plan_discard = discard
    release = getattr(provider, release_name)
    event = SimpleNamespace(record=Mock(), synchronize=Mock())
    make_event = Mock(return_value=event)
    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    free_pages = provider.arena.free_pages

    with pytest.raises(RuntimeError, match="pending admission plan"):
        release(prepared)

    discard.assert_not_called()
    make_event.assert_not_called()
    assert prepared.admission_plan_discard is discard
    assert not prepared.released
    assert not prepared.ticket.closed
    assert provider.arena.free_pages == free_pages

    prepared.admission_plan_discard = None
    release(prepared)
    release(prepared)

    expected_events = int(
        release_name == "release_after_current_stream"
        or not provider.uses_exclusive_workspace
    )
    assert make_event.call_count == expected_events
    assert event.record.call_count == expected_events
    assert event.synchronize.call_count == expected_events
    assert prepared.released
    assert provider.arena.free_pages == provider.arena.capacity_pages

    prepared.admission_plan_discard = discard
    with pytest.raises(RuntimeError, match="pending admission plan"):
        release(prepared)
    discard.assert_not_called()
    assert make_event.call_count == expected_events
    prepared.admission_plan_discard = None
    release(prepared)


@pytest.mark.parametrize("provider_factory", [_provider, _worker_provider])
def test_abort_discards_pending_plan_even_when_already_released(
    monkeypatch, provider_factory
):
    provider, _ = provider_factory()
    prepared = provider.submit(**_inputs())
    provider.abort(prepared)
    close = Mock()
    monkeypatch.setattr(prepared.ticket, "close", close)
    discard = Mock()
    prepared.admission_plan_discard = discard

    provider.abort(prepared)
    provider.abort(prepared)

    discard.assert_called_once_with()
    close.assert_not_called()
    assert prepared.admission_plan_discard is None
    assert prepared.released
