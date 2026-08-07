# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.unified_kv.admission import AdmissionCommand, AdmissionResult
from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyStateStore,
)
from vllm.v1.unified_kv.split_attention import UNSELECTED_SLOT
from vllm.v1.unified_kv.staging import StagingArena, StagingArenaGeometry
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
    if not hasattr(torch.ops, "_C") or not hasattr(
        torch.ops._C, "unified_kv_staging_plan"
    ):
        pytest.skip("stable Unified KV staging planner is not built")

    token_request_ordinals = torch.tensor([10, 20, 10, 30], dtype=torch.int64)
    selected_token_pages = torch.tensor(
        [[0, 3], [1, 5], [2, 2], [3, 1], [1, 5], [0, 2]],
        dtype=torch.int64,
    )
    expected_pages = torch.tensor(
        [[10, 2], [10, 3], [20, 5], [30, 1]], dtype=torch.int64
    )
    expected_mapping = torch.tensor([1, 2, 0, 3, 2, 0], dtype=torch.int64)

    old_num_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single_thread = torch.ops._C.unified_kv_staging_plan(
            selected_token_pages, token_request_ordinals
        )
        torch.set_num_threads(max(2, old_num_threads))
        multi_thread = torch.ops._C.unified_kv_staging_plan(
            selected_token_pages.repeat((256, 1)),
            token_request_ordinals.repeat(256),
        )
    finally:
        torch.set_num_threads(old_num_threads)

    assert torch.equal(single_thread[0], expected_pages)
    assert torch.equal(single_thread[1], expected_mapping)
    assert torch.equal(multi_thread[0], expected_pages)
    assert torch.equal(multi_thread[1], expected_mapping.repeat(256))
