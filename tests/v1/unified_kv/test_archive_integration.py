# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for archive completion, freeze, and metadata wiring."""

from dataclasses import fields
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.v1.unified_kv import config, replacement, staging_provider, warm_metadata
from vllm.v1.unified_kv.archive import ArchivePage, ArchiveSourceMirror
from vllm.v1.unified_kv.replacement import (
    PendingRemapCoordinator,
    PendingRemapKey,
    ReplacementScratchArena,
)
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def isolate_archive_sources(monkeypatch):
    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})


def _mirror(generation=3, epoch=5):
    return ArchiveSourceMirror(
        request_generation=generation,
        handoff_epoch=epoch,
        producer_pages_by_layer={"full": (11, 12), "swa": (21, 22)},
        conserve_pool=True,
    )


def _pending(on_commit, on_abort=None):
    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    key = PendingRemapKey("request", 3, "full", 0, 1, 0, 1)
    persistent = torch.zeros((2, 2, 4), dtype=torch.uint8)
    pending = coordinator.reserve_and_overwrite(
        key,
        source_cache=torch.ones_like(persistent),
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=8,
        writeback_seq=9,
        on_commit=on_commit,
        on_abort=on_abort,
    )
    assert pending is not None
    return coordinator, key


@pytest.mark.parametrize("lease_exempt", [False, True])
def test_archive_source_hold_survives_exhausted_lease(lease_exempt):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _MAX_UNIFIED_KV_LEASE_RENEWALS,
    )

    worker = SimpleNamespace(
        _reqs_to_send={"archive-source": 1.0, "ordinary": 2.0},
        _unified_kv_lease_exempt={"archive-source"} if lease_exempt else set(),
        _unified_kv_lease_renewals={
            "archive-source": _MAX_UNIFIED_KV_LEASE_RENEWALS,
        },
        _lease_extension=10.0,
        _archive=SimpleNamespace(holds_request=lambda req: req == "archive-source"),
        consumer_notification_counts_by_req={},
        xfer_stats=Mock(),
        _reqs_to_process={"archive-source", "ordinary"},
    )
    finished = set()
    NixlBaseConnectorWorker._expire_leased_sends(worker, 20.0, finished)
    assert finished == {"ordinary"}
    assert worker._reqs_to_send == {"archive-source": 30.0}
    assert worker._reqs_to_process == {"archive-source"}
    worker._archive.holds_request = lambda _: False
    NixlBaseConnectorWorker._expire_leased_sends(worker, 40.0, finished)
    assert finished == {"ordinary", "archive-source"}
    assert not worker._reqs_to_send


def test_archive_event_aggregation_keeps_per_event_rank():
    left_event = {"kind": "complete", "archive_id": "a", "rank": 0, "payload": {}}
    right_event = {"kind": "complete", "archive_id": "b", "rank": 1, "payload": {}}
    left = UnifiedKVWarmPageWorkerMetadata.from_candidates(
        {}, worker_ranks=(0,), expected_workers=2, archive_events=(left_event,)
    )
    right = UnifiedKVWarmPageWorkerMetadata.from_candidates(
        {}, worker_ranks=(1,), expected_workers=2, archive_events=(right_event,)
    )
    combined = left.aggregate(right)
    assert combined.worker_ranks == (0, 1)
    assert combined.archive_events == (left_event, right_event)
    for archive_id, rank in (("a", 0), ("b", 1)):
        assert {
            event["rank"]
            for event in combined.archive_events
            if event["archive_id"] == archive_id
        } == {rank}
    assert combined.aggregate(left).archive_events == (
        left_event,
        right_event,
        left_event,
    )


def test_remap_commits_cpu_mapping_before_archive_source():
    mirror = _mirror()
    mirror.mark_decode_owned("full", (0,), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    observed = []
    coordinator, key = _pending(lambda _: observed.append(mirror.snapshot()))
    assert mirror.snapshot()["full"] == (-1, 12)
    coordinator.complete(key)
    assert observed[0]["full"] == (-1, 12)
    assert mirror.snapshot()["full"] == (12, -1)
    assert coordinator.committed_writebacks == 1
    assert not coordinator.has_pending


def test_failed_remap_does_not_publish_archive_source():
    mirror = _mirror()
    mirror.mark_decode_owned("full", (0,), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    expected = mirror.snapshot()
    committed, aborted = Mock(), Mock()
    coordinator, key = _pending(committed, aborted)
    coordinator.complete(key, success=False)
    committed.assert_not_called()
    aborted.assert_called_once()
    assert mirror.snapshot() == expected
    assert coordinator.committed_writebacks == 0


def test_released_archive_source_does_not_receive_completion():
    mirror = _mirror()
    mirror.mark_decode_owned("full", (0,), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    coordinator, key = _pending(Mock())
    replacement.release_archive_source("request")
    coordinator.complete(key)
    assert mirror.snapshot()["full"] == (-1, 12)
    assert coordinator.committed_writebacks == 1


def test_old_completion_does_not_invalidate_current_generation_source():
    old = _mirror(generation=3)
    replacement.register_archive_source("request", old)
    committed = Mock()
    coordinator, key = _pending(committed)
    current = _mirror(generation=4)
    replacement.register_archive_source("request", current)
    expected = current.snapshot()
    coordinator.complete(key)
    committed.assert_called_once()
    assert not old.valid
    assert current.valid
    assert current.snapshot() == expected
    assert replacement._ARCHIVE_SOURCE_MIRRORS["request"] is current
    assert coordinator.committed_writebacks == 1


def test_repeated_source_registration_is_idempotent():
    mirror = _mirror()
    replacement.register_archive_source("request", mirror)
    replacement.register_archive_source("request", mirror)
    assert mirror.valid
    assert replacement._ARCHIVE_SOURCE_MIRRORS["request"] is mirror


def test_late_old_source_registration_does_not_replace_new_generation():
    current, old = _mirror(generation=4), _mirror(generation=3)
    replacement.register_archive_source("request", current)
    replacement.register_archive_source("request", old)
    assert not old.valid
    assert current.valid
    assert replacement._ARCHIVE_SOURCE_MIRRORS["request"] is current


def test_invalidated_sources_never_return_stale_pages():
    mirrors = [_mirror(), _mirror()]
    for index, mirror in enumerate(mirrors):
        replacement.register_archive_source(f"request-{index}", mirror)
    replacement.invalidate_archive_sources()
    assert all(not mirror.valid and mirror.snapshot() == {} for mirror in mirrors)


@pytest.fixture
def freeze_case(monkeypatch):
    archive = SimpleNamespace(events=[], offer=Mock(), start=Mock(), poll=Mock())
    worker = object.__new__(NixlPullConnectorWorker)
    worker.shutdown = Mock()
    worker._archive = archive
    worker.tp_rank = 0
    worker.world_size = 2
    worker._archive_mirrors = {"request": _mirror()}
    worker._archive_peer_versions = {"producer": {0: 1}}
    worker._archive_pending_offers = {}
    worker._archive_cancelled_pending = {}
    worker._archive_frozen_requests = {}
    worker._archive_local_retired = {}
    worker._archive_local_finished = set()
    worker._unified_kv_conserve_pool = True
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=("full",)),
            SimpleNamespace(layer_names=("swa",)),
        ]
    )
    spec = dict(
        archive_id="archive",
        producer_request_id="producer-request",
        consumer_request_id="request",
        prefill_request_id=7,
        request_generation=9,
        consumer_generation=3,
        handoff_epoch=5,
        producer_engine_id="producer",
        consumer_engine_id="consumer",
        tp_size=2,
        num_prompt_tokens=8,
        token_ids=tuple(range(16)),
        block_hashes=(b"h0", b"h1", b"h2", b"h3"),
        hash_block_size=4,
        hash_fingerprint="sha256:seed0",
        groups=(
            dict(group_id=0, layer_names=("full",), block_size=4),
            dict(group_id=1, layer_names=("swa",), block_size=4, sliding_window=6),
        ),
        scheduler_blocks=((-1, 2, 3, 4), (0, 0, 7, 8)),
        computed_tokens=16,
        scheduler_block_size=4,
        use_eagle=False,
        producer_computed_tokens=8,
    )
    metadata = NixlConnectorMetadata()
    metadata.unified_kv_archive_commands = (
        dict(kind="freeze", archive_id="archive", request_id="request", spec=spec),
    )
    rows = [[-1, 2, 3, 4], [5, 6, 7, 8]]
    calls = []
    snapshot = Mock(side_effect=lambda _: (calls.append("snapshot") or (3, rows)))
    ready = SimpleNamespace(query=Mock(return_value=False), record=Mock())
    monkeypatch.setattr(torch.cuda, "Event", lambda: ready)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    monkeypatch.setattr(
        staging_provider,
        "drain_archive_remaps",
        lambda *, wait=False: calls.append(("drain", wait)),
    )
    return SimpleNamespace(
        worker=worker,
        spec=spec,
        metadata=metadata,
        rows=rows,
        snapshot=snapshot,
        ready=ready,
        calls=calls,
    )


def test_freeze_drains_before_snapshot_and_ignores_released_swa_head(freeze_case):
    case = freeze_case
    case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    assert case.calls == [("drain", True), "snapshot"]
    plan, event = case.worker._archive_pending_offers["archive"]
    assert event is case.ready
    event.record.assert_called_once_with("stream")
    assert plan.num_tokens == 16
    assert tuple(page for page in plan.pages if page.layer_name == "swa") == (
        ArchivePage("swa", 2, "decode", 7),
        ArchivePage("swa", 3, "decode", 8),
    )
    assert case.rows[1] == [5, 6, 7, 8]
    case.worker._archive.offer.assert_not_called()


def test_freeze_does_not_trust_positive_swa_id_released_by_scheduler(freeze_case):
    case = freeze_case
    case.spec["scheduler_blocks"] = ((-1, 2, 3, 4), (0, 0, 7, 0))
    case.worker._archive_mirrors["request"].mark_decode_owned(
        "swa", (0, 1), request_generation=3, handoff_epoch=5
    )
    case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    assert case.worker._archive_pending_offers == {}
    assert case.worker._archive.events[0]["kind"] == "failed"
    assert "recoverable" in case.worker._archive.events[0]["payload"]["reason"]
    case.worker._archive.offer.assert_not_called()
    case.ready.record.assert_not_called()


@pytest.mark.parametrize(
    "invalid", ["mirror", "snapshot_generation", "mirror_generation", "epoch"]
)
def test_freeze_rejects_invalid_provenance_or_generation(freeze_case, invalid):
    case = freeze_case
    if invalid == "mirror":
        case.worker._archive_mirrors["request"].valid = False
    elif invalid == "snapshot_generation":
        case.snapshot.side_effect = lambda _: (2, case.rows)
    elif invalid == "mirror_generation":
        case.worker._archive_mirrors["request"] = _mirror(generation=2)
    else:
        case.worker._archive_mirrors["request"] = _mirror(epoch=4)
    case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    assert case.worker._archive_pending_offers == {}
    assert case.worker._archive.events[0]["kind"] == "failed"
    case.worker._archive.offer.assert_not_called()


def test_frozen_plan_survives_row_deletion_but_waits_for_gpu_event(freeze_case):
    case = freeze_case
    case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    plan, _ = case.worker._archive_pending_offers["archive"]
    case.rows.clear()
    case.snapshot.side_effect = AssertionError("live request row was removed")
    case.worker._poll_archives()
    case.worker._archive.offer.assert_not_called()
    assert case.worker._archive_holds_request("request")
    case.ready.query.return_value = True
    case.worker._poll_archives()
    case.worker._archive.offer.assert_called_once_with(plan)
    assert case.worker._archive_pending_offers == {}
    assert case.calls == [("drain", True), "snapshot"]


def test_archive_poll_only_drains_for_pending_terminal_requests(freeze_case):
    worker = freeze_case.worker
    worker._demand_terminal_pending = set()
    worker._poll_archives()
    assert freeze_case.calls == []
    worker._demand_terminal_pending.add("finished-request")
    worker._poll_archives()
    assert freeze_case.calls == [("drain", False)]
    assert worker._archive.poll.call_count == 2


def test_cancel_pending_freeze_waits_for_event_without_sending_offer(freeze_case):
    case = freeze_case
    worker = case.worker
    worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    cancel = dict(kind="cancel", archive_id="archive", request_id="request")
    metadata = NixlConnectorMetadata()
    metadata.unified_kv_archive_commands = (cancel,)
    worker._refresh_unified_kv_lease_exempt = Mock()
    worker._ready_requests = Queue()
    worker._send_heartbeats = Mock()
    worker._step_peer_fetch = Mock()
    worker.start_load_kv(metadata)
    assert worker._archive_cancelled_pending == {"archive": cancel}
    assert all(not call.args[0] for call in worker._archive.start.call_args_list)
    worker._archive.start.reset_mock()
    worker._poll_archives()
    worker._archive.start.assert_not_called()
    worker._archive.offer.assert_not_called()
    case.ready.query.return_value = True
    worker._poll_archives()
    worker._archive.start.assert_not_called()
    assert worker._archive_local_retired == {"archive": "request"}
    assert worker._archive.events[-1] == {
        "kind": "retired",
        "archive_id": "archive",
        "rank": 0,
        "payload": {"request_id": "request", "committed": False},
    }
    worker._archive.offer.assert_not_called()
    assert worker._archive_pending_offers == {}
    assert worker._archive_cancelled_pending == {}


def test_track_archive_sources_use_local_generation_and_per_layer_rows(freeze_case):
    worker = freeze_case.worker
    meta = SimpleNamespace(
        remote=SimpleNamespace(block_ids=((31, 32), (41, 42))),
        local_request_generation=6,
        request_generation=9,
        handoff_epoch=7,
    )
    worker._track_archive_source("new-request", meta)
    mirror = worker._archive_mirrors["new-request"]
    assert mirror.request_generation == 6
    assert mirror.handoff_epoch == 7
    assert mirror.snapshot() == {"full": (31, 32), "swa": (41, 42)}
    assert replacement._ARCHIVE_SOURCE_MIRRORS["new-request"] is mirror


@pytest.mark.parametrize(
    ("archive_enabled", "prompt_tokens", "budget", "expected"),
    [
        (True, 130, 2, [0, 2]),
        (False, 130, 2, [0, 1]),
        (True, 192, 2, [0, 1]),
        (True, 130, 1, [2]),
    ],
)
def test_archive_handoff_keeps_writable_prompt_tail_within_budget(
    monkeypatch, archive_enabled, prompt_tokens, budget, expected
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        MLAAttentionSpec,
    )

    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: config.UnifiedKVConfig(
            enabled=True,
            role="producer",
            conserve_pool=False,
            archive_enabled=archive_enabled,
            warm_policy="score_topk",
            warm_page_budget=budget,
            resident_page_ratio=-1,
            csa_storage_page_size=16,
        ),
    )
    layer = "model.layers.2.attn"
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    scheduler = SimpleNamespace(
        engine_id="producer",
        kv_cache_config=KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec([layer], spec)],
        ),
        _unified_kv_warm_candidates={
            "request": {
                layer: warm_metadata.UnifiedKVWarmPageCandidate(
                    request_id="request",
                    layer_name=layer,
                    compressed_topk_indices=torch.tensor([0, 1, 16]),
                    storage_page_size=16,
                    prompt_logical_pages=3,
                )
            }
        },
        blocks_per_sw=[0],
    )
    request = SimpleNamespace(
        request_id="request",
        num_prompt_tokens=prompt_tokens,
        request_generation=0,
    )
    handoff = NixlBaseConnectorScheduler._build_unified_kv_producer_handoff(
        scheduler, request, ([1, 2, 3],)
    )
    assert handoff.warm_pages_by_layer[layer] == expected
    assert len(handoff.warm_pages_by_layer[layer]) == budget


def test_drain_archive_remaps_visits_each_pending_coordinator(monkeypatch):
    providers = []
    for _ in range(2):
        provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
        provider._pending_remap_coordinator = SimpleNamespace(has_pending=True)
        provider._peer_fetch = object()
        provider.drain_pending_remaps = Mock()
        providers.append(provider)
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", providers)
    staging_provider.drain_archive_remaps(wait=True)
    for provider in providers:
        provider.drain_pending_remaps.assert_called_once_with(wait=True)


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("bound_first", [False, True])
def test_archive_drain_uses_bound_layer_for_shared_coordinator(
    monkeypatch, wait, bound_first
):
    committed = Mock()
    coordinator, key = _pending(committed)
    coordinator.register_descriptor(0, 9, (key,))
    session = SimpleNamespace(
        poll_writeback_completions=Mock(side_effect=[((0, 9, 0, 0),), ()])
    )
    providers = []
    for bound in (bound_first, not bound_first, True):
        provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
        provider._pending_remap_coordinator = coordinator
        provider._peer_fetch = session if bound else None
        provider._pending_descriptor_keys = {}
        providers.append(provider)
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", providers)

    staging_provider.drain_archive_remaps(wait=wait)
    committed.assert_called_once()
    session.poll_writeback_completions.assert_called_once()
    assert not coordinator.has_pending


def test_archive_drain_does_not_let_idle_coordinator_consume_live_completion(
    monkeypatch,
):
    committed = Mock()
    active, key = _pending(committed)
    active.register_descriptor(0, 9, (key,))
    idle = PendingRemapCoordinator(
        ReplacementScratchArena(num_slots=1, storage_block_size=2, payload_width=4)
    )
    session = SimpleNamespace(
        poll_writeback_completions=Mock(side_effect=[((0, 9, 0, 0),), ()])
    )
    providers = []
    for coordinator in (idle, active):
        provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
        provider._pending_remap_coordinator = coordinator
        provider._peer_fetch = session
        provider._pending_descriptor_keys = {}
        providers.append(provider)
    mirror = _mirror()
    replacement.register_archive_source("other-request", mirror)
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", providers)

    staging_provider.drain_archive_remaps()
    committed.assert_called_once()
    session.poll_writeback_completions.assert_called_once()
    assert not active.has_pending
    assert mirror.valid


@pytest.mark.parametrize("wait", [False, True])
def test_archive_drain_before_peer_fetch_negotiation_is_noop(monkeypatch, wait):
    coordinator = PendingRemapCoordinator(
        ReplacementScratchArena(num_slots=1, storage_block_size=2, payload_width=4)
    )
    provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
    provider._pending_remap_coordinator = coordinator
    provider._peer_fetch = None
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", [provider])

    staging_provider.drain_archive_remaps(wait=wait)
    assert not coordinator.has_pending


@pytest.mark.parametrize("wait", [False, True])
def test_archive_drain_with_pending_remap_still_requires_session(monkeypatch, wait):
    committed = Mock()
    coordinator, key = _pending(committed)
    provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
    provider._pending_remap_coordinator = coordinator
    provider._peer_fetch = None
    monkeypatch.setattr(staging_provider, "_ARCHIVE_STAGING_PROVIDERS", [provider])

    with pytest.raises(RuntimeError, match="require a peer-fetch session"):
        staging_provider.drain_archive_remaps(wait=wait)
    committed.assert_not_called()
    assert coordinator.has_pending
    coordinator.complete(key, success=False)


def test_unknown_writeback_descriptor_invalidates_archive_sources(monkeypatch):
    mirror = _mirror()
    replacement.register_archive_source("request", mirror)
    coordinator = PendingRemapCoordinator(
        ReplacementScratchArena(num_slots=1, storage_block_size=2, payload_width=4)
    )
    provider = SimpleNamespace(
        _pending_remap_coordinator=coordinator,
        _peer_fetch=SimpleNamespace(poll_writeback_completions=lambda: ((0, 9, 0, 0),)),
        _pending_descriptor_keys={},
    )
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(writeback_drain_timeout_ms=100),
    )
    staging_provider.UnifiedKVStagingProvider.drain_pending_remaps(provider)
    assert not mirror.valid
    assert mirror.snapshot() == {}


@pytest.fixture
def warm_ack_case(freeze_case, monkeypatch):
    from vllm.v1.unified_kv import warm_pins

    worker = freeze_case.worker
    worker._pending_warm_releases = {
        "request": dict(
            prefill_request_id=7,
            producer_request_id="producer-request",
            request_generation=9,
            handoff_epoch=5,
            pages_by_group={0: (0,), 1: (0,)},
            decode_owned_pages_by_group={0: (0,)},
        )
    }
    worker._warm_release_sent = {"request"}
    release_pins = Mock()
    monkeypatch.setattr(warm_pins, "release_warm_pins", release_pins)
    return worker, release_pins


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prefill_request_id", 8),
        ("producer_request_id", "wrong-request"),
        ("request_generation", 8),
        ("handoff_epoch", 4),
    ],
)
def test_wrong_warm_ack_does_not_update_source_or_release_pin(
    warm_ack_case, field, value
):
    worker, release_pins = warm_ack_case
    kwargs = dict(
        prefill_request_id=7,
        producer_request_id="producer-request",
        request_generation=9,
        handoff_epoch=5,
    )
    kwargs[field] = value
    before = worker._archive_mirrors["request"].snapshot()
    worker.on_unified_kv_warm_ack(**kwargs)
    assert worker._archive_mirrors["request"].snapshot() == before
    assert "request" in worker._pending_warm_releases
    assert worker._warm_release_sent == {"request"}
    release_pins.assert_not_called()


@pytest.mark.parametrize("conserve_pool", [False, True])
def test_warm_ack_retires_released_sources_and_duplicate_keeps_writeback(
    warm_ack_case, conserve_pool
):
    worker, release_pins = warm_ack_case
    worker._unified_kv_conserve_pool = conserve_pool
    kwargs = dict(
        prefill_request_id=7,
        producer_request_id="producer-request",
        request_generation=9,
        handoff_epoch=5,
    )
    worker.on_unified_kv_warm_ack(**kwargs)
    mirror = worker._archive_mirrors["request"]
    assert mirror.snapshot() == {"full": (-1, 12), "swa": (-1, 22)}
    assert worker._pending_warm_releases == {}
    assert worker._warm_release_sent == set()
    if conserve_pool:
        release_pins.assert_called_once_with("request")
        mirror.complete_swap("full", 1, 0, 10, request_generation=3)
    else:
        release_pins.assert_not_called()
    before = mirror.snapshot()
    worker.on_unified_kv_warm_ack(**kwargs)
    assert mirror.snapshot() == before
    assert release_pins.call_count == int(conserve_pool)


def test_archive_metadata_defaults_do_not_share_pending_commands():
    left, right = NixlConnectorMetadata(), NixlConnectorMetadata()
    assert left.unified_kv_archive_commands == ()
    left.unified_kv_archive_commands = ({"kind": "cancel", "archive_id": "a"},)
    assert right.unified_kv_archive_commands == ()
    assert (
        next(
            field
            for field in fields(NixlAgentMetadata)
            if field.name == "archive_protocol_version"
        ).default
        == 0
    )


@pytest.mark.parametrize("role", ["producer", "consumer"])
def test_build_worker_metadata_delivers_archive_events_on_both_engines(
    monkeypatch, role
):
    event = {"kind": "complete", "archive_id": "a", "rank": 1, "payload": {}}
    archive = SimpleNamespace(take_events=Mock(side_effect=[(event,), ()]))
    worker = SimpleNamespace(
        _archive=archive, tp_rank=1, world_size=2, _unified_kv_warm_releases={}
    )
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(enabled=True, role=role, producer_apc=False),
    )
    monkeypatch.setattr(
        warm_metadata,
        "get_unified_kv_warm_page_collector",
        lambda: SimpleNamespace(take_all=lambda: {}),
    )
    meta = NixlBaseConnectorWorker.build_connector_worker_meta(worker)
    assert meta.archive_events == (event,)
    assert meta.worker_ranks == (1,)
    assert meta.expected_workers == 2
    assert NixlBaseConnectorWorker.build_connector_worker_meta(worker) is None


@pytest.mark.parametrize("boundary", ["update", "snapshot", "drain"])
@pytest.mark.parametrize("discard_fails", [False, True], ids=["retired", "unretired"])
def test_runner_pending_plan_guard_precedes_archive_and_row_reuse(
    monkeypatch, boundary, discard_fails
):
    from vllm.v1.unified_kv import worker_placement
    from vllm.v1.worker import gpu_model_runner

    order = []
    request = SimpleNamespace(request_generation=3, block_ids=[[1, 2, 3]])

    class Requests(dict):
        def pop(self, *args):
            order.append("requests.pop")
            return super().pop(*args)

    requests = Requests(request=request)
    prepared = SimpleNamespace(staging_cache=object())
    plan = SimpleNamespace(prepared=prepared, accept=Mock())
    pipeline = SimpleNamespace(_plan_ticket=plan)

    def discard():
        order.append("discard")
        if discard_fails:
            raise RuntimeError("injected unretired discard")
        pipeline._plan_ticket = None
        prepared.admission_plan_discard = None

    plan.discard = discard
    prepared.admission_plan_discard = discard
    monkeypatch.setattr(worker_placement, "_ADMISSION_PIPELINE", pipeline)
    real_guard = worker_placement.assert_no_pending_admission_plan

    def guard():
        order.append("guard")
        real_guard()

    monkeypatch.setattr(worker_placement, "assert_no_pending_admission_plan", guard)
    ordinary_drain = Mock(side_effect=lambda: order.append("ordinary_drain"))
    monkeypatch.setattr(worker_placement, "drain_admission_pipeline", ordinary_drain)
    lru = SimpleNamespace(clear_request=Mock())
    live_table = torch.tensor([[9, -1, 11]], dtype=torch.int32).numpy()
    runner = SimpleNamespace(
        requests=requests,
        _unified_kv_worker_lru=lru,
        _unified_kv_deferred_admission_error=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        input_batch=SimpleNamespace(
            req_id_to_index={"request": 0},
            remove_request=Mock(),
            block_table=SimpleNamespace(
                block_tables=[
                    SimpleNamespace(
                        blocks_per_kv_block=1,
                        num_blocks_per_row=[3],
                        block_table=SimpleNamespace(np=live_table),
                    )
                ]
            ),
        ),
    )
    snapshot_blocks = gpu_model_runner.GPUModelRunner._snapshot_unified_kv_block_ids
    runner._snapshot_unified_kv_block_ids = Mock(
        side_effect=lambda req: snapshot_blocks(runner, req)
    )

    def prepare_archive(metadata, snapshot):
        order.append("archive_snapshot")
        snapshot("request")

    connector = SimpleNamespace(
        prepare_unified_kv_archives=Mock(side_effect=prepare_archive)
    )
    monkeypatch.setattr(gpu_model_runner, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(gpu_model_runner, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(split_attention_enabled=True),
    )
    expected_error = (
        "injected unretired discard"
        if discard_fails
        else "unreceived admission plan escaped its layer"
    )
    with pytest.raises(RuntimeError, match=expected_error):
        if boundary == "update":
            gpu_model_runner.GPUModelRunner._update_states(
                runner,
                SimpleNamespace(
                    finished_req_ids={"request"}, kv_connector_metadata=object()
                ),
            )
        elif boundary == "snapshot":
            gpu_model_runner.GPUModelRunner._snapshot_unified_kv_block_ids(
                runner, "request"
            )
        else:
            gpu_model_runner.GPUModelRunner._drain_unified_kv_admission(runner)

    assert order == ["guard", "discard"]
    connector.prepare_unified_kv_archives.assert_not_called()
    runner._snapshot_unified_kv_block_ids.assert_not_called()
    lru.clear_request.assert_not_called()
    runner.input_batch.remove_request.assert_not_called()
    ordinary_drain.assert_not_called()
    plan.accept.assert_not_called()
    assert requests == {"request": request}
    assert request.block_ids == [[1, 2, 3]]
    assert live_table.tolist() == [[9, -1, 11]]
    assert runner.input_batch.req_id_to_index == {"request": 0}
    assert runner._unified_kv_deferred_admission_error is None
    if discard_fails:
        assert pipeline._plan_ticket is plan
        assert plan.prepared is prepared
        assert prepared.admission_plan_discard is discard
    else:
        assert pipeline._plan_ticket is None
        assert prepared.admission_plan_discard is None
