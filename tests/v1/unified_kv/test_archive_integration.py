# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for archive completion, freeze, and metadata wiring."""

from dataclasses import fields
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import threading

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


@pytest.fixture(autouse=True)
def drain_connector_fault_latch():
    """The connector fault latch is process-wide; never leak it across tests."""
    from vllm.v1.unified_kv import peer_fetch

    peer_fetch.take_connector_fault()
    yield
    peer_fetch.take_connector_fault()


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


def test_archive_source_publishes_before_completion_without_releasing_scratch():
    mirror = _mirror()
    mirror.mark_decode_owned("full", (0,), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    mirror.complete_swap = Mock(wraps=mirror.complete_swap)
    observed = []
    coordinator, key = _pending(lambda _: observed.append(mirror.snapshot()))
    assert mirror.snapshot()["full"] == (-1, 12)

    replacement.publish_archive_swaps((key,), 9)
    assert mirror.snapshot()["full"] == (12, -1)
    assert coordinator.has_pending
    assert len(coordinator.pinned_page_keys) == 2
    assert coordinator.scratch.free_slots == 0
    assert coordinator.committed_writebacks == 0
    coordinator.drain(poll=lambda: ())
    assert coordinator.scratch.free_slots == 0

    coordinator.complete(key)
    assert observed[0]["full"] == (12, -1)
    mirror.complete_swap.assert_called_once_with(
        "full", 1, 0, 9, request_generation=3
    )
    assert coordinator.committed_writebacks == 1
    assert not coordinator.has_pending
    assert not coordinator.pinned_page_keys
    assert coordinator.scratch.free_slots == 1


def test_archive_publish_replays_disjoint_swaps_without_double_applying():
    mirror = ArchiveSourceMirror(
        request_generation=3,
        handoff_epoch=5,
        producer_pages_by_layer={"full": (11, 12, 13, 14)},
        conserve_pool=True,
    )
    mirror.mark_decode_owned("full", (0, 1), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    keys = (
        PendingRemapKey("request", 3, "full", 0, 2, 0, 1),
        PendingRemapKey("request", 3, "full", 0, 3, 1, 2),
    )
    replacement.publish_archive_swaps(keys, 9)
    assert mirror.valid
    assert mirror.snapshot()["full"] == (13, 14, -1, -1)
    replacement.publish_archive_swaps(keys, 9)
    assert mirror.valid
    assert mirror.snapshot()["full"] == (13, 14, -1, -1)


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
    replacement.publish_archive_swaps((key,), 9)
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
    replacement.publish_archive_swaps((key,), 9)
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
    archive = SimpleNamespace(
        events=[],
        offer=Mock(),
        start=Mock(),
        poll=Mock(),
        holds_request=Mock(return_value=False),
    )
    worker = object.__new__(NixlPullConnectorWorker)
    worker.shutdown = Mock()
    worker._warm_ack_owner_conflicts = set()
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
    worker._demand_terminal_timeout_s = 30.0
    worker._demand_terminal_deadlines = {}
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


@pytest.mark.parametrize("completion", ["success", "fault", "timeout"])
def test_freeze_joins_publish_then_waits_for_producer_before_snapshot(
    freeze_case, monkeypatch, completion
):
    from vllm.v1.unified_kv import writeback_worker
    from vllm.v1.unified_kv.peer_fetch import PeerFetchFault

    case = freeze_case
    mirror = case.worker._archive_mirrors["request"]
    mirror.mark_decode_owned("full", (0,), request_generation=3, handoff_epoch=5)
    replacement.register_archive_source("request", mirror)
    coordinator, key = _pending(None)
    coordinator.register_descriptor(0, 9, (key,))
    snapshots = Mock(wraps=mirror.snapshot)
    monkeypatch.setattr(mirror, "snapshot", snapshots)
    order = []

    def join_publish():
        order.append("publish")
        replacement.publish_archive_swaps((key,), 9)
        assert coordinator.has_pending and coordinator.scratch.free_slots == 0
        snapshots.assert_not_called()

    def poll():
        snapshots.assert_not_called()
        assert coordinator.has_pending and coordinator.scratch.free_slots == 0
        order.append("poll")
        if order.count("poll") == 1 or completion == "timeout":
            return ()
        return ((0, 9, int(completion == "fault"), 0),)

    provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
    provider._pending_remap_coordinator = coordinator
    provider._peer_fetch = SimpleNamespace(
        poll_writeback_completions=poll,
        read_writeback_descriptors=lambda: (),
        read_control=lambda: {},
    )
    provider._pending_descriptor_keys = {}
    monkeypatch.setattr(
        config, "get_unified_kv_config",
        lambda: SimpleNamespace(writeback_drain_timeout_ms=0),
    )
    monkeypatch.setattr(
        writeback_worker, "get_bg_copy_worker",
        lambda: SimpleNamespace(drain=join_publish),
    )
    monkeypatch.setattr(
        staging_provider, "drain_archive_remaps",
        lambda *, wait=False: provider.drain_pending_remaps(wait=wait),
    )
    if completion != "success":
        with pytest.raises(PeerFetchFault):
            case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
        snapshots.assert_not_called()
        case.snapshot.assert_not_called()
        case.worker._archive.offer.assert_not_called()
        assert not case.worker._archive_pending_offers
        assert coordinator.has_pending
        assert len(coordinator.pinned_page_keys) == 2
        assert coordinator.scratch.free_slots == 0
        return
    case.worker.prepare_unified_kv_archives(case.metadata, case.snapshot)
    assert order == ["publish", "poll", "poll"]
    snapshots.assert_called_once()
    assert coordinator.scratch.free_slots == 1
    assert not coordinator.has_pending
    case.worker._archive.offer.assert_not_called()
    case.worker._poll_archives()
    case.worker._archive.offer.assert_not_called()
    case.ready.query.return_value = True
    case.worker._poll_archives()
    case.worker._archive.offer.assert_called_once()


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
    # A restore holding the request already drained its writebacks at freeze.
    worker._archive.holds_request.return_value = True
    worker._poll_archives()
    assert freeze_case.calls == [("drain", False)]


def test_terminal_notifications_skip_the_reap_while_an_archive_holds_them(
    freeze_case, monkeypatch
):
    from vllm.v1.unified_kv import writeback_worker

    reap = Mock(side_effect=RuntimeError("stop after the reap"))
    monkeypatch.setattr(writeback_worker, "reap_native_writebacks", reap)
    worker = freeze_case.worker
    worker._demand_terminal_pending = {"finished-request"}
    worker._archive.holds_request.return_value = True
    worker._send_demand_terminal_notifications()
    reap.assert_not_called()
    worker._archive.holds_request.return_value = False
    with pytest.raises(RuntimeError, match="stop after the reap"):
        worker._send_demand_terminal_notifications()
    reap.assert_called_once()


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


def test_restore_only_consumer_registers_no_source_mirror(freeze_case):
    # A registered mirror makes every writeback retire by replaying remaps.
    worker = freeze_case.worker
    worker._archive_tracks_sources = False
    meta = SimpleNamespace(
        remote=SimpleNamespace(block_ids=((31, 32), (41, 42))),
        local_request_generation=6,
        request_generation=9,
        handoff_epoch=7,
    )
    worker._track_archive_source("restore-only", meta)
    assert "restore-only" not in worker._archive_mirrors
    assert "restore-only" not in replacement._ARCHIVE_SOURCE_MIRRORS


@pytest.mark.parametrize(
    ("archive_enabled", "prompt_tokens", "budget", "expected"),
    [
        (True, 130, 2, [0, 2]),
        (False, 130, 2, [0, 2]),
        (True, 192, 2, [0, 1]),
        (True, 130, 1, [2]),
    ],
)
def test_handoff_keeps_partial_prompt_tail_warm_within_budget(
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
        kv_transfer_params=None,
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


def test_warm_ack_updates_source_before_unpin_and_publish(freeze_case, monkeypatch):
    from vllm.v1.unified_kv import warm_pins
    from vllm.v1.unified_kv.worker_placement import AdmissionPipeline

    monkeypatch.setattr(warm_pins, "_PINS", {})
    monkeypatch.setattr(warm_pins, "_BY_GROUP", {})
    monkeypatch.setattr(warm_pins, "_KEYS", {})
    worker = freeze_case.worker
    worker.engine_id = "consumer"
    worker._peer_fetch_negotiator = object()
    worker._pending_warm_releases = {}
    worker._warm_release_sent = set()
    meta = SimpleNamespace(
        remote=SimpleNamespace(
            engine_id="producer", request_id="producer-request", prefill_request_id=7
        ),
        request_generation=3,
        local_request_generation=3,
        handoff_epoch=5,
        static_warm_transfers=[SimpleNamespace(
            transfer_mode="partial", namespace_id=0, logical_page_ids=(0,)
        )],
    )
    worker._queue_initial_handoff_release("request", meta)
    pins = warm_pins.warm_pin_keys(layer_name="full", group_idx=0)
    native = SimpleNamespace(submit_plan=Mock())
    pipeline = SimpleNamespace(
        _plan_ticket=None, _pending=False, _tag=0, _worker=native
    )
    tensor = torch.zeros((1, 1), dtype=torch.int32)
    AdmissionPipeline.submit_plan(
        pipeline,
        prepared=SimpleNamespace(staging_partition=0),
        page_ids=tensor, remote_pages=tensor, token_to_req=tensor, is_valid=tensor,
        layer_name="full", group_idx=0,
        request_ids=("request",), request_generations=(3,),
        prompt_lens=(8,), access_steps=(1,), tokens_per_page=4, num_requests=1,
        block_table_cpu=tensor, block_table_row_lens=tensor,
        row_index_map={}, pending_remap_keys=set(pins),
    )
    assert native.submit_plan.call_args.args[-1] == [[0]]
    mirror = worker._archive_mirrors["request"]
    release = warm_pins.release_warm_pins

    def release_after_source_update(request):
        assert mirror.snapshot()["full"] == (-1, 12)
        assert warm_pins.warm_pin_keys(layer_name="full", group_idx=0) == pins
        release(request)

    monkeypatch.setattr(warm_pins, "release_warm_pins", release_after_source_update)
    worker.on_unified_kv_warm_ack(
        prefill_request_id=7, producer_request_id="producer-request",
        request_generation=3, handoff_epoch=5,
    )
    assert not warm_pins.warm_pin_keys(layer_name="full", group_idx=0)
    replacement.register_archive_source("request", mirror)
    key = PendingRemapKey("request", 3, "full", 0, 1, 0, 1)
    replacement.publish_archive_swaps((key,), 9)
    assert mirror.valid and mirror.snapshot()["full"] == (12, -1)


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


def test_s4_warm_ack_owner_change_keeps_pins_and_release_payload(warm_ack_case):
    from vllm.v1.unified_kv import peer_fetch

    worker, release_pins = warm_ack_case
    mirror = worker._archive_mirrors["request"]
    payload = worker._pending_warm_releases["request"]
    payload["pages_by_group"] = {0: (0,)}
    kwargs = dict(
        prefill_request_id=7, producer_request_id="producer-request",
        request_generation=9, handoff_epoch=5,
    )
    worker.on_unified_kv_warm_ack(**kwargs)
    assert mirror.valid and mirror.snapshot()["full"] == (-1, 12)
    release_pins.assert_called_once_with("request")
    assert peer_fetch.take_connector_fault() is None
    # A swap published afterwards moved the producer block onto the page a
    # second, delayed release now also claims as decode-owned. That contest
    # is what this ACK loses, so it must keep every release input. The fault
    # is latched, not raised: this runs past the step's fault check.
    mirror.complete_swap("full", 1, 0, 5, request_generation=3)
    assert mirror.valid and mirror.snapshot()["full"] == (12, -1)
    worker._pending_warm_releases["request"] = dict(
        payload, pages_by_group={0: (1,)}
    )
    worker._warm_release_sent = {"request"}
    worker.on_unified_kv_warm_ack(**kwargs)
    fault = peer_fetch.take_connector_fault()
    assert fault is not None and fault[0] == "warm_ack_owner"
    assert "request" in fault[1]
    assert worker._warm_ack_owner_conflicts == {"request"}
    assert "request" in worker._pending_warm_releases
    assert worker._warm_release_sent == {"request"}
    assert release_pins.call_count == 1
    # A retried ACK must not silently drop what the conflict retained.
    worker.on_unified_kv_warm_ack(**kwargs)
    assert "request" in worker._pending_warm_releases
    assert release_pins.call_count == 1
    assert peer_fetch.take_connector_fault() is None


def test_s4_warm_ack_releases_pins_for_a_mirror_invalidated_earlier(warm_ack_case):
    worker, release_pins = warm_ack_case
    mirror = worker._archive_mirrors["request"]
    # Archival is already off for this request (replaced registration, absent
    # producer directory, lost descriptor). This ACK changes no owner, and it
    # is the only path that releases the payload and the warm pins.
    mirror.invalidate("replaced_registration")
    worker.on_unified_kv_warm_ack(
        prefill_request_id=7, producer_request_id="producer-request",
        request_generation=9, handoff_epoch=5,
    )
    assert mirror.invalid_reason == "replaced_registration"
    assert mirror.snapshot() == {}
    assert worker._pending_warm_releases == {}
    assert worker._warm_release_sent == set()
    release_pins.assert_called_once_with("request")


def _shutdown_session(ledger, freed, *, closed=False):
    from vllm.v1.unified_kv.peer_fetch import PeerFetchSession

    session = object.__new__(PeerFetchSession)
    session._closed = False
    session._ready = True
    session._native_writeback_binding = False
    session._native_writeback_ledger = ledger
    session._writeback_enabled = True
    session._publish_worker = None
    session._control_ptr = 11
    session._request_ptr = 22
    session._writeback_descriptor_ptr = 33
    session._writeback_scratch_ptr = 44
    session._publish_flags_ptr = 55
    session._ext = SimpleNamespace(
        free_device=lambda pointer: freed.append(pointer),
        free_publish_flags=lambda pointer: freed.append(("flags", pointer)),
    )
    return session


def test_s4_session_close_without_stop_proof_retains_every_region(monkeypatch):
    from vllm.v1.unified_kv import writeback_worker

    monkeypatch.setattr(writeback_worker, "_WORKER", None)
    closes = []
    monkeypatch.setattr(
        writeback_worker, "close_bg_copy_worker",
        lambda **kwargs: closes.append(kwargs),
    )
    freed = []
    # An unbound ledger owns its own invariants and reports which one refused.
    ledger = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(closed=False),
        close=Mock(
            side_effect=RuntimeError(
                "writeback ledger close requires verified remote stop"
            )
        ),
    )
    session = _shutdown_session(ledger, freed)
    with pytest.raises(RuntimeError, match="verified remote stop"):
        session.close()
    ledger.close.assert_called_once_with(remote_stopped=False)
    # The refusal precedes every side effect: the executor is not dismantled,
    # nothing is released, and a later proven close can still finish teardown.
    assert closes == []
    assert freed == []
    assert session._closed is False
    assert session._control_ptr == 11 and session._writeback_scratch_ptr == 44


def test_s4_session_close_with_stop_proof_closes_through_its_worker(monkeypatch):
    from vllm.v1.unified_kv import writeback_worker

    closes = []
    monkeypatch.setattr(
        writeback_worker, "close_bg_copy_worker",
        lambda **kwargs: closes.append(kwargs),
    )
    freed = []
    # A bound ledger must never be closed directly: its worker is the only
    # path allowed to, so the proof has to travel there.
    ledger = SimpleNamespace(
        snapshot=Mock(side_effect=AssertionError("bound ledger inspected")),
        close=Mock(side_effect=AssertionError("bound ledger closed directly")),
    )
    monkeypatch.setattr(
        writeback_worker, "_WORKER", SimpleNamespace(_ledger=ledger),
    )
    session = _shutdown_session(ledger, freed)
    session.close(remote_stopped=True)
    assert closes == [{"remote_stopped": True}]
    assert freed == [11, 22, 33, 44, ("flags", 55)]
    assert session._closed is True and session._ready is False
    assert session._control_ptr == 0 and session._writeback_scratch_ptr == 0


def test_s4_negotiator_shutdown_retains_session_when_stop_is_unproven(caplog):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        peer_fetch_negotiation,
    )

    negotiator = object.__new__(peer_fetch_negotiation.PeerFetchNegotiator)
    negotiator._hosts_lock = threading.Lock()
    host = SimpleNamespace(close=Mock())
    negotiator._hosts = {"consumer": host}
    for name in (
        "_ready_payloads", "_page_table", "_request_owners",
        "_request_generations", "_owner_bind_sent", "_owner_bound",
        "_warm_done_seen",
    ):
        setattr(negotiator, name, {})
    negotiator._warm_done_seen = set()
    session = SimpleNamespace(
        close=Mock(side_effect=RuntimeError("no verified producer stop"))
    )
    negotiator._session = session

    with caplog.at_level("ERROR"):
        negotiator.shutdown()

    # The hosts this process runs for its consumers are closed, but they are
    # not proof about this session's producer, so the session is retained.
    host.close.assert_called_once_with()
    assert negotiator._session is session
    assert "retained its IPC regions" in caplog.text


def test_s4_terminal_timeout_retains_binding_for_a_non_ledger_backend(monkeypatch):
    from vllm.v1.unified_kv import warm_pins, writeback_worker

    # No native ledger exists, so the ledger query contributes nothing. The
    # deadline branch must still honour the live coordinator, or a timeout
    # would retire a binding whose writeback is unretired.
    monkeypatch.setattr(writeback_worker, "_WORKER", None)
    monkeypatch.setattr(replacement, "_ACTIVE_COORDINATORS", [])
    monkeypatch.setattr(warm_pins, "_PINS", {})
    monkeypatch.setattr(warm_pins, "_BY_GROUP", {})
    monkeypatch.setattr(warm_pins, "_KEYS", {})
    coordinator, _ = _pending(lambda *args, **kwargs: None)
    replacement.register_pending_coordinator(coordinator)
    assert writeback_worker.reap_native_writebacks() == frozenset()
    assert replacement.pending_writeback_request_ids() == frozenset({"request"})

    worker = object.__new__(NixlPullConnectorWorker)
    worker.shutdown = Mock()
    worker._archive = None
    worker._archive_holds_request = Mock(return_value=False)
    worker._peer_fetch_negotiator = SimpleNamespace(retire_request_owner=Mock())
    worker._pending_warm_releases = {"request": {"prefill_request_id": 7}}
    worker._warm_release_sent = {"request"}
    worker._unified_kv_conserve_pool = True
    worker.world_size = 1
    worker._demand_terminal_pending = {"request"}
    worker._demand_terminal_notified = {}
    worker._demand_terminal_deadlines = {"request": 0.0}
    worker._demand_terminal_drain_reported = set()
    worker._recving_transfers = {}
    worker._demand_fetch_requests = {
        "request": SimpleNamespace(
            remote=SimpleNamespace(
                engine_id="producer",
                request_id="producer-request",
                prefill_request_id=7,
            )
        )
    }
    worker.tp_mappings = {"producer": SimpleNamespace(all_source_ranks=[0])}
    worker._remote_agents = {"producer": {0: "agent-0"}}
    worker.nixl_wrapper = SimpleNamespace(send_notif=Mock())
    worker.xfer_stats = SimpleNamespace(record_failed_notification=Mock())

    worker._send_demand_terminal_notifications()

    assert worker._demand_terminal_pending == {"request"}
    assert "request" in worker._demand_fetch_requests
    assert worker._demand_terminal_deadlines == {"request": 0.0}
    assert "request" in worker._pending_warm_releases
    worker.nixl_wrapper.send_notif.assert_not_called()
    worker._peer_fetch_negotiator.retire_request_owner.assert_not_called()
    with pytest.raises(RuntimeError, match="cannot retire"):
        worker._retire_request_binding("request")


def test_terminal_deadline_waits_for_the_archive_to_release_the_request(
    monkeypatch,
):
    from vllm.v1.unified_kv import writeback_worker

    # A restore can hold a finished request longer than the terminal timeout.
    # Its notification must still reach the producer once the restore retires,
    # or the producer keeps the request's pages until its lease renewals end.
    monkeypatch.setattr(writeback_worker, "reap_native_writebacks", frozenset)
    monkeypatch.setattr(replacement, "pending_writeback_request_ids", frozenset)
    held = {"request"}
    worker = object.__new__(NixlPullConnectorWorker)
    worker.shutdown = Mock()
    worker._archive_holds_request = lambda req_id: req_id in held
    worker._retire_request_binding = Mock()
    worker.world_size = 1
    worker._demand_terminal_timeout_s = 30.0
    worker._demand_terminal_pending = {"request"}
    worker._demand_terminal_notified = {}
    worker._demand_terminal_deadlines = {"request": 0.0}
    worker._demand_terminal_drain_reported = set()
    worker._recving_transfers = {}
    worker._demand_fetch_requests = {
        "request": SimpleNamespace(
            remote=SimpleNamespace(engine_id="producer", request_id="producer-request")
        )
    }
    worker.tp_mappings = {"producer": SimpleNamespace(all_source_ranks=[0])}
    worker._remote_agents = {"producer": {0: "agent-0"}}
    worker.nixl_wrapper = SimpleNamespace(send_notif=Mock())
    worker.xfer_stats = SimpleNamespace(record_failed_notification=Mock())

    worker._send_demand_terminal_notifications()

    worker.nixl_wrapper.send_notif.assert_not_called()
    assert worker._demand_terminal_pending == {"request"}
    assert worker._demand_terminal_deadlines["request"] > 0.0

    held.clear()
    worker._send_demand_terminal_notifications()

    worker.nixl_wrapper.send_notif.assert_called_once_with(
        "agent-0", notif_msg=b"producer-request:1"
    )
    worker._retire_request_binding.assert_called_once_with("request")
    assert worker._demand_terminal_pending == set()
    assert worker._demand_terminal_deadlines == {}


def test_s4_lifecycle_replay_does_not_create_an_executor(monkeypatch):
    from vllm.v1.unified_kv import writeback_worker

    monkeypatch.setattr(writeback_worker, "_WORKER", None)
    allocate = Mock(side_effect=AssertionError("lifecycle hook started an executor"))
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", allocate)
    assert writeback_worker.reap_native_writebacks() == frozenset()
    reference = SimpleNamespace(_ledger=None, reap=Mock())
    monkeypatch.setattr(writeback_worker, "_WORKER", reference)
    assert writeback_worker.reap_native_writebacks() == frozenset()
    reference.reap.assert_not_called()
    closed = SimpleNamespace(
        _ledger=SimpleNamespace(
            snapshot=Mock(side_effect=AssertionError("closed ledger queried"))
        ),
        _closed=True,
        reap=Mock(side_effect=AssertionError("closed ledger replayed")),
    )
    monkeypatch.setattr(writeback_worker, "_WORKER", closed)
    assert writeback_worker.reap_native_writebacks() == frozenset()
    allocate.assert_not_called()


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
