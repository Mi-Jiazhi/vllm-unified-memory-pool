# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.v1.unified_kv.admission import (
    AdmissionCommand,
    AdmissionResult,
    UnifiedKVAdmissionCommandMetadata,
    UnifiedKVAdmissionRuntimeCounters,
    UnifiedKVAdmissionWorkerMetadata,
    admission_command_from_plan,
)
from vllm.v1.unified_kv.decode_cache import AdmissionPlan
from vllm.v1.unified_kv.residency import ResidencyKey

pytestmark = pytest.mark.cpu_test


def make_result(**overrides) -> AdmissionResult:
    fields = dict(
        request_id="request",
        namespace_id=2,
        layer_name="layer.0",
        logical_page_id=4,
        action="install",
        copy_completed=True,
        target_block_id=11,
        victim_logical_page_id=3,
        fetch_epoch=7,
        staged_version=9,
        victim_version=8,
        staged_score=1.5,
        victim_score=1.0,
        worker_step=12,
    )
    fields.update(overrides)
    return AdmissionResult(**fields)


def make_command(**overrides) -> AdmissionCommand:
    fields = dict(
        request_id="request",
        namespace_id=2,
        layer_name="layer.0",
        logical_page_id=4,
        staging_fetch_epoch=7,
        staged_version=9,
        target_block_id=11,
        victim_logical_page_id=3,
        victim_version=8,
        victim_fetch_epoch=6,
        staged_score=1.5,
        victim_score=1.0,
    )
    fields.update(overrides)
    return AdmissionCommand(**fields)


def test_staging_only_and_install_invariants():
    staging = make_result(
        action="staging_only", copy_completed=False, target_block_id=None
    )
    assert staging.target_block_id is None
    assert not staging.copy_completed

    with pytest.raises(ValueError, match="staging_only"):
        make_result(action="staging_only", copy_completed=True, target_block_id=None)
    with pytest.raises(ValueError, match="staging_only"):
        make_result(action="staging_only", copy_completed=False, target_block_id=1)
    with pytest.raises(ValueError, match="install"):
        make_result(action="install", copy_completed=False)
    with pytest.raises(ValueError, match="non-negative"):
        make_result(target_block_id=-1)


def test_aggregate_deduplicates_exact_results_and_stably_sorts():
    first = make_result(request_id="z", logical_page_id=2)
    second = make_result(request_id="a", logical_page_id=8)
    metadata = UnifiedKVAdmissionWorkerMetadata((first, second)).aggregate(
        UnifiedKVAdmissionWorkerMetadata((first,))
    )
    assert metadata.results == (second, first)


def test_aggregate_rejects_conflicting_same_identity():
    first = make_result()
    conflict = make_result(target_block_id=12)
    with pytest.raises(ValueError, match="Conflicting"):
        UnifiedKVAdmissionWorkerMetadata((first,)).aggregate(
            UnifiedKVAdmissionWorkerMetadata((conflict,))
        )


def test_command_validates_target_and_identity():
    command = make_command(victim_logical_page_id=None, victim_version=None)
    assert command.identity == ("request", 2, 0, "layer.0", 4, 7)

    with pytest.raises(ValueError, match="target_block_id"):
        make_command(target_block_id=-1)
    with pytest.raises(ValueError, match="target_block_id"):
        make_command(target_block_id=True)
    with pytest.raises(ValueError, match="victim_fetch_epoch"):
        make_command(victim_fetch_epoch=-1)


def test_admission_command_from_install_plan():
    plan = AdmissionPlan(
        staged_key=ResidencyKey(2, "request", 4),
        action="install",
        target_block_id=11,
        expected_staged_version=9,
        expected_staged_epoch=7,
        staged_score=1.5,
    )

    assert admission_command_from_plan(plan, "layer.0") == make_command(
        victim_logical_page_id=None,
        victim_version=None,
        victim_fetch_epoch=None,
        victim_score=None,
    )


def test_admission_command_from_plan_rejects_non_install_inputs():
    staged_key = ResidencyKey(2, "request", 4)
    assert (
        admission_command_from_plan(
            AdmissionPlan(
                staged_key=staged_key,
                action="staging_only",
                expected_staged_epoch=7,
            ),
            "layer.0",
        )
        is None
    )
    assert (
        admission_command_from_plan(
            AdmissionPlan(
                staged_key=staged_key,
                action="install",
                target_block_id=11,
                expected_staged_version=9,
            ),
            "layer.0",
        )
        is None
    )


def test_admission_command_from_plan_rejects_victim_replacement():
    plan = AdmissionPlan(
        staged_key=ResidencyKey(2, "request", 4),
        action="install",
        target_block_id=11,
        expected_staged_version=9,
        expected_staged_epoch=7,
        victim_key=ResidencyKey(2, "request", 3),
    )

    assert admission_command_from_plan(plan, "layer.0") is None


def test_command_metadata_aggregate_deduplicates_and_rejects_conflicts():
    first = make_command(request_id="z", logical_page_id=2)
    second = make_command(request_id="a", logical_page_id=8)
    metadata = UnifiedKVAdmissionCommandMetadata((first, second)).aggregate(
        UnifiedKVAdmissionCommandMetadata((first,))
    )
    assert metadata.commands == (second, first)

    with pytest.raises(ValueError, match="Conflicting"):
        UnifiedKVAdmissionCommandMetadata((first,)).aggregate(
            UnifiedKVAdmissionCommandMetadata(
                (make_command(request_id="z", logical_page_id=2, target_block_id=12),)
            )
        )


def test_command_metadata_msgspec_and_multi_wrapper():
    command = make_command()
    metadata = UnifiedKVAdmissionCommandMetadata((command,))
    encoded = msgspec.msgpack.encode(metadata)
    assert (
        msgspec.msgpack.decode(encoded, type=UnifiedKVAdmissionCommandMetadata)
        == metadata
    )
    wrapped = MultiKVConnectorMetadata(metadata=(metadata,))
    assert wrapped.metadata == (metadata,)


def test_multi_connector_admission_command_binding_routes_and_validates():
    class Connector:
        def __init__(self):
            self.commands = []

        def bind_unified_kv_admission_commands(self, metadata):
            self.commands.append(metadata)

    first_connector = Connector()
    second_connector = Connector()
    multi = object.__new__(MultiConnector)
    multi._connectors = [first_connector, second_connector]

    command = make_command(
        victim_logical_page_id=None,
        victim_version=None,
        victim_fetch_epoch=None,
        victim_score=None,
    )
    metadata = UnifiedKVAdmissionCommandMetadata((command,))
    multi.bind_unified_kv_admission_commands(metadata)
    assert first_connector.commands == [metadata]
    assert second_connector.commands == [metadata]

    with pytest.raises(ValueError, match="victim metadata"):
        multi.bind_unified_kv_admission_commands(
            UnifiedKVAdmissionCommandMetadata((make_command(),))
        )

    child = UnifiedKVAdmissionCommandMetadata((command,))
    multi.bind_unified_kv_admission_commands(
        MultiKVConnectorMetadata(metadata=(child, None))
    )
    assert first_connector.commands[-1] == child
    assert second_connector.commands[-1] is None


def test_multi_connector_forwards_staged_candidates_to_all_children():
    class Connector:
        def __init__(self):
            self.candidates = []
            self.finished = []

        def record_unified_kv_staged_candidate(self, candidate):
            self.candidates.append(candidate)

        def release_unified_kv_staging(self, request_ids):
            self.finished.append(request_ids)

    first = Connector()
    second = Connector()
    multi = object.__new__(MultiConnector)
    multi._connectors = [first, second]
    candidate = object()
    multi.record_unified_kv_staged_candidate(candidate)
    multi.release_unified_kv_staging({"req"})
    assert first.candidates == [candidate]
    assert second.candidates == [candidate]
    assert first.finished == [{"req"}]
    assert second.finished == [{"req"}]


def test_multi_connector_optional_admission_metadata():
    class Connector:
        def __init__(self, metadata):
            self.metadata = metadata

        def build_unified_kv_admission_worker_meta(self):
            return self.metadata

    first = make_result(request_id="a")
    second = make_result(request_id="b")
    multi = object.__new__(MultiConnector)
    multi._connectors = [
        Connector(UnifiedKVAdmissionWorkerMetadata((first,))),
        Connector(None),
        Connector(UnifiedKVAdmissionWorkerMetadata((second,))),
    ]
    metadata = multi.build_unified_kv_admission_worker_meta()
    assert metadata is not None
    assert metadata.results == (first, second)

    multi._connectors = [Connector(None)]
    assert multi.build_unified_kv_admission_worker_meta() is None


def test_runtime_counters_snapshot_merge_and_nixl_stats_interval():
    counters = UnifiedKVAdmissionRuntimeCounters()
    counters.record_candidate_dedup()
    counters.record_worker_copy(2)
    counters.record_duplicate_read(3)
    counters.record_retained_hit(4)
    counters.record_retained_release(2)
    counters.set_retained_occupancy(3)
    snapshot = counters.snapshot()
    counters.record_worker_rejected()
    assert snapshot.worker_rejected == 0

    other = UnifiedKVAdmissionRuntimeCounters(worker_retained=2)
    snapshot.merge(other)
    assert snapshot.worker_retained == 2

    stats = NixlKVConnectorStats()
    stats.record_admission_interval(snapshot)
    assert not stats.is_empty()
    reduced = stats.reduce()
    assert reduced["Admission candidate_dedup"] == 1
    assert reduced["Admission worker_copy"] == 2
    assert reduced["Admission duplicate_read"] == 3
    assert reduced["Admission retained_hit"] == 4
    assert reduced["Admission retained_release"] == 2
    assert reduced["Admission worker_retained"] == 2
    assert reduced["Admission retained_occupancy"] == 3
    interval = stats.clone_and_reset()
    assert interval.data["admission_intervals"]
    assert stats.is_empty()
