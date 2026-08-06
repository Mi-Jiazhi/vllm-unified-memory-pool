# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    NixlPackedLayerRegion,
    RemoteMeta,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.staging_fetch import (
    NixlUnifiedKVStagingFetchBackend,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.unified_kv.admission import (
    AdmissionCommand,
    AdmissionResult,
    UnifiedKVAdmissionCommandMetadata,
)
from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff
from vllm.v1.unified_kv.staging_fetch import (
    StagingPageGeometry,
    StagingPageRequest,
)
from vllm.v1.unified_kv.static_transfer import (
    build_static_warm_group_transfer_plan,
)

pytestmark = pytest.mark.cpu_test


def test_packed_layer_descriptors_use_frame_stride_and_payload_bytes():
    regions = (
        NixlPackedLayerRegion(
            layer_name="layer.0",
            namespace_id=0,
            region_ordinal=0,
            payload_bytes=9344,
            slot_bytes=9792,
            frame_stride_bytes=20000,
            layer_offset_bytes=128,
            num_blocks=2,
        ),
        NixlPackedLayerRegion(
            layer_name="layer.1",
            namespace_id=1,
            region_ordinal=1,
            payload_bytes=9344,
            slot_bytes=9792,
            frame_stride_bytes=20000,
            layer_offset_bytes=10000,
            num_blocks=2,
        ),
    )

    blocks = NixlBaseConnectorWorker._build_packed_layer_blocks(1_000_000, 3, regions)

    assert blocks == [
        (1_000_128, 9344, 3),
        (1_020_128, 9344, 3),
        (1_010_000, 9344, 3),
        (1_030_000, 9344, 3),
    ]


def test_nixl_staging_fetch_uses_producer_mapping_and_region_descriptor():
    calls = []

    class Wrapper:
        def make_prepped_xfer(self, *args, **kwargs):
            calls.append((args, kwargs))
            return 77

        def transfer(self, handle):
            calls.append(("transfer", handle))

        def check_xfer_state(self, handle):
            return "DONE"

        def get_xfer_telemetry(self, handle):
            return {}

        def release_xfer_handle(self, handle):
            calls.append(("release", handle))

    layer = "model.layers.2.self_attn"
    region = NixlPackedLayerRegion(
        layer_name=layer,
        namespace_id=0,
        region_ordinal=3,
        payload_bytes=9344,
        slot_bytes=9792,
        frame_stride_bytes=20000,
        layer_offset_bytes=100,
        num_blocks=128,
    )
    worker = SimpleNamespace(
        world_size=4,
        tp_rank=2,
        _demand_fetch_requests={
            "req": ReqMeta(
                local_block_ids=(),
                local_physical_block_ids=(),
                tp_size=4,
                remote=RemoteMeta(
                    block_ids=((17, 4, 99),),
                    host="127.0.0.1",
                    port=5559,
                    engine_id="producer",
                    request_id="producer-req",
                ),
            )
        },
        transfer_topo=SimpleNamespace(
            get_engine_info=lambda engine_id: SimpleNamespace(remote_tp_size=4)
        ),
        remote_packed_layer_regions={"producer": {2: {layer: region}}},
        remote_packed_layer_xfer_handles={"producer": {2: 600}},
        nixl_wrapper=Wrapper(),
        _active_demand_fetch_handles=set(),
        _engine_last_active={},
        xfer_stats=SimpleNamespace(
            record_transfer=lambda telemetry: None,
            record_failed_transfer=lambda: None,
        ),
    )
    backend = object.__new__(NixlUnifiedKVStagingFetchBackend)
    backend._worker = worker
    backend._layer_geometries = {
        layer: StagingPageGeometry(
            storage_block_size=16,
            payload_bytes=9344,
            source_slot_bytes=9792,
            destination_slot_bytes=9792,
        )
    }
    backend._local_handles = {layer: 500}
    backend._default_timeout_s = 1.0

    ticket = backend.submit_batch(
        [
            StagingPageRequest(
                request_id="req",
                layer_name=layer,
                namespace_id=0,
                logical_page_id=1,
                staging_slot=5,
                fetch_epoch=1,
            )
        ]
    )
    ticket.wait()

    make_args, make_kwargs = calls[0]
    assert make_args == ("READ", 500, [5], 600, [3 * 128 + 4])
    assert make_kwargs == {"notif_msg": ""}
    assert calls[1] == ("transfer", 77)
    assert calls[-1] == ("release", 77)


def test_demand_terminal_notification_releases_directory_once():
    sent = []
    worker = object.__new__(NixlPullConnectorWorker)
    worker.world_size = 4
    worker._demand_terminal_pending = {"local-req"}
    worker._demand_terminal_notified = {}
    worker._demand_terminal_deadlines = {}
    worker._recving_transfers = {}
    worker._demand_fetch_requests = {
        "local-req": ReqMeta(
            local_block_ids=(),
            local_physical_block_ids=(),
            tp_size=4,
            remote=RemoteMeta(
                block_ids=((17, 4, 99),),
                host="127.0.0.1",
                port=5559,
                engine_id="producer",
                request_id="producer-req",
            ),
        )
    }
    worker.tp_mappings = {
        "producer": SimpleNamespace(all_source_ranks=[2]),
    }
    worker._remote_agents = {"producer": {2: "agent-2"}}
    worker.nixl_wrapper = SimpleNamespace(
        send_notif=lambda agent, notif_msg: sent.append((agent, notif_msg))
    )
    worker.xfer_stats = SimpleNamespace(record_failed_notification=lambda: None)

    worker._send_demand_terminal_notifications()
    worker._send_demand_terminal_notifications()

    assert sent == [("agent-2", b"producer-req:4")]
    assert worker._demand_fetch_requests == {}
    assert worker._demand_terminal_pending == set()


def test_nixl_metadata_keeps_full_remote_page_directory():
    layer_name = "model.layers.2.self_attn"
    num_pages = 3
    handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={layer_name: [0, 2]},
        logical_page_count_by_layer={layer_name: num_pages},
        storage_page_size_by_layer={layer_name: 16},
        remote_owner_by_layer={layer_name: "producer"},
        transfer_mode_by_layer={layer_name: "partial"},
    )
    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
    )
    full_remote_block_ids = ([17, 4, 99],)
    plan = build_static_warm_group_transfer_plan(
        handoff=handoff,
        kv_cache_config=kv_cache_config,
        local_block_ids=([30, 31],),
        remote_block_ids=full_remote_block_ids,
    )
    params = {
        "remote_block_ids": full_remote_block_ids,
        "remote_engine_id": "producer",
        "remote_request_id": "req",
        "remote_host": "127.0.0.1",
        "remote_port": 1234,
    }
    metadata = NixlConnectorMetadata()

    metadata.add_new_req_to_recv(
        "req",
        plan.local_block_ids,
        params,
        static_warm_transfers=plan.transfers,
        initial_remote_block_ids=plan.remote_block_ids,
    )

    req_meta = metadata.reqs_to_recv["req"]
    assert len(req_meta.static_warm_transfers) == 1
    transfer = req_meta.static_warm_transfers[0]
    assert transfer.logical_page_ids == (0, 2)
    assert transfer.source_block_ids == (17, 99)
    assert transfer.target_block_ids == (30, 31)
    assert req_meta.remote is not None
    assert req_meta.remote.block_ids == ((17, 4, 99),)
    assert req_meta.initial_remote_block_ids == ((17, 99),)


def _free_target_command(**overrides) -> AdmissionCommand:
    fields = dict(
        request_id="req",
        namespace_id=3,
        layer_name="model.layers.0.attn",
        logical_page_id=2,
        staging_fetch_epoch=7,
        staged_version=4,
        target_block_id=11,
        victim_logical_page_id=None,
        victim_version=None,
        victim_fetch_epoch=None,
        staged_score=2.5,
        victim_score=None,
    )
    fields.update(overrides)
    return AdmissionCommand(**fields)


def _admission_result(**overrides) -> AdmissionResult:
    fields = dict(
        request_id="req",
        namespace_id=3,
        layer_name="model.layers.0.attn",
        logical_page_id=2,
        action="install",
        copy_completed=True,
        target_block_id=11,
        victim_logical_page_id=None,
        fetch_epoch=7,
        staged_version=4,
        victim_version=None,
        staged_score=2.5,
        victim_score=None,
        worker_step=0,
        victim_fetch_epoch=None,
    )
    fields.update(overrides)
    return AdmissionResult(**fields)


def test_nixl_worker_binds_commands_drains_results_and_advances_step():
    worker = object.__new__(NixlBaseConnectorWorker)
    command = _free_target_command()

    worker.bind_unified_kv_admission_commands(
        UnifiedKVAdmissionCommandMetadata(commands=(command,))
    )
    assert worker._unified_kv_worker_step == 1
    assert worker.get_unified_kv_admission_command(command.identity) == command

    worker.record_unified_kv_admission_result(_admission_result())
    metadata = worker.build_unified_kv_admission_worker_meta()
    assert metadata is not None
    assert metadata.results[0].worker_step == 1
    assert worker.build_unified_kv_admission_worker_meta() is None

    # Each bind represents a new step and replaces, rather than accumulates,
    # the command table. An empty step must not reuse the prior command.
    worker.bind_unified_kv_admission_commands(None)
    assert worker._unified_kv_worker_step == 2
    assert worker.get_unified_kv_admission_command(command.identity) is None


def test_nixl_worker_records_staged_candidates_without_commands():
    worker = object.__new__(NixlBaseConnectorWorker)
    worker._unified_kv_worker_step = 4
    candidate = SimpleNamespace(
        key=SimpleNamespace(
            request_id="req",
            namespace_id=3,
            layer_name="model.layers.0.attn",
            logical_page_id=2,
            fetch_epoch=7,
        )
    )

    worker.record_unified_kv_staged_candidate(candidate)
    assert worker._unified_kv_staged_candidates[0].action == "staging_only"
    assert worker._unified_kv_staged_candidates[0].identity == (
        "req",
        3,
        0,
        "model.layers.0.attn",
        2,
        7,
    )
    identity = ("req", 3, 0, "model.layers.0.attn", 2, 7)
    assert worker.get_unified_kv_admission_command(identity) is None

    from vllm.v1.unified_kv.admission import UnifiedKVAdmissionWorkerMetadata

    metadata = worker.build_unified_kv_admission_worker_meta()
    assert metadata is not None
    if "staged_candidates" in getattr(
        UnifiedKVAdmissionWorkerMetadata, "__dataclass_fields__", {}
    ):
        assert metadata.staged_candidates[0].identity == identity
    else:
        assert metadata.results[0].identity == identity


def test_nixl_worker_drops_stale_candidate_by_generation():
    worker = object.__new__(NixlBaseConnectorWorker)
    worker._unified_kv_worker_step = 1
    worker.set_unified_kv_request_generations({"req": 2})
    candidate = SimpleNamespace(
        key=SimpleNamespace(
            request_id="req",
            namespace_id=3,
            layer_name="model.layers.0.attn",
            logical_page_id=2,
            fetch_epoch=7,
            request_generation=1,
        )
    )

    worker.record_unified_kv_staged_candidate(candidate)

    assert worker._unified_kv_staged_candidates == []
    candidate.key.request_generation = 2
    worker.record_unified_kv_staged_candidate(candidate)
    assert len(worker._unified_kv_staged_candidates) == 1


def test_nixl_worker_rejects_victim_commands():
    worker = object.__new__(NixlBaseConnectorWorker)
    command = _free_target_command(
        victim_logical_page_id=1,
        victim_version=2,
        victim_fetch_epoch=3,
        victim_score=1.0,
    )

    with pytest.raises(ValueError, match="free targets only"):
        worker.bind_unified_kv_admission_commands(
            UnifiedKVAdmissionCommandMetadata(commands=(command,))
        )


def test_nixl_scheduler_queues_only_free_target_commands():
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._pending_unified_kv_admission_commands = {}
    command = _free_target_command()

    scheduler.queue_unified_kv_admission_commands(
        UnifiedKVAdmissionCommandMetadata(commands=(command,))
    )
    assert scheduler._pending_unified_kv_admission_commands == {
        command.identity: command
    }

    victim_command = _free_target_command(
        victim_logical_page_id=1,
        victim_version=2,
        victim_fetch_epoch=3,
        victim_score=1.0,
    )
    with pytest.raises(ValueError, match="Victim admission commands"):
        scheduler.queue_unified_kv_admission_commands(
            UnifiedKVAdmissionCommandMetadata(commands=(victim_command,))
        )
