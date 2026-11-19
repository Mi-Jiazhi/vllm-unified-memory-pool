# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import unified_kv_mps_worker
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
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.staging_fetch import (
    NixlUnifiedKVStagingFetchBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_OWNER_BIND,
    UKV_GPU_OWNER_BOUND,
    UKV_GPU_READY,
    UKV_GPU_REJECT,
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
    StaticWarmTransferSpec,
    build_static_warm_group_transfer_plan,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("failure", [PermissionError, OSError, TypeError, ValueError])
def test_writeback_timing_export_keeps_previous_snapshot(
    monkeypatch, tmp_path, failure
):
    monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", str(tmp_path))
    ext = SimpleNamespace(
        prefill_writeback_timing=lambda: {
            "prefill_device": 0,
            "decode_device": 4,
            "records": [],
        }
    )
    unified_kv_mps_worker._dump_writeback_timing(ext)
    (path,) = tmp_path.glob("*.json")
    previous = path.read_bytes()
    warning = Mock()
    monkeypatch.setattr(unified_kv_mps_worker.logger, "warning", warning)
    monkeypatch.setattr(
        unified_kv_mps_worker.json, "dump", Mock(side_effect=failure("export failed"))
    )

    unified_kv_mps_worker._dump_writeback_timing(ext)

    warning.assert_called_once()
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("timing_enabled", [False, True])
def test_writeback_timing_export_failure_preserves_control(
    monkeypatch, tmp_path, timing_enabled
):
    if timing_enabled:
        monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", raising=False)
    events = []

    def snapshot():
        events.append("snapshot")
        return {"prefill_device": 0, "decode_device": 4, "records": []}

    ext = Mock()
    ext.prefill_writeback_timing.side_effect = snapshot
    ext.prefill_stop_worker.side_effect = lambda: events.append("stop")
    ext.close_region.side_effect = lambda _: events.append("close")
    ext.prefill_worker_running.return_value = True
    ext.prefill_installed_count.return_value = 0
    ext.row_metadata_stats.return_value = []
    conn = Mock()
    conn.recv.side_effect = [
        {"cmd": "init", "payload": {}},
        {"cmd": "health"},
        {"cmd": "shutdown"},
    ]
    conn.poll.return_value = True
    conn.send.side_effect = lambda message: events.append(message["type"])
    monkeypatch.setattr(
        unified_kv_mps_worker, "_run_init", Mock(return_value={b"ipc": 123})
    )
    monkeypatch.setattr(unified_kv_mps_worker, "load_extension", lambda: ext)
    monkeypatch.setattr(
        unified_kv_mps_worker.time, "monotonic", Mock(side_effect=[0, 3, 3, 3])
    )
    monkeypatch.setattr(
        unified_kv_mps_worker.json, "dump", Mock(side_effect=OSError("disk full"))
    )
    warning = Mock()
    monkeypatch.setattr(unified_kv_mps_worker.logger, "warning", warning)

    unified_kv_mps_worker.run_mps_worker_main(conn)

    expected = ["health", "stop", "close", "ack"]
    if timing_enabled:
        expected = ["snapshot", "health", "stop", "close", "snapshot", "ack"]
    assert events == expected
    assert warning.call_count == (2 if timing_enabled else 0)
    ext.prefill_stop_worker.assert_called_once()
    ext.close_region.assert_called_once_with(123)
    assert conn.send.call_args.args[0] == {"type": "ack", "cmd": "shutdown"}
    assert not list(tmp_path.glob("*.tmp"))


def test_writeback_timing_native_failure_is_not_suppressed(monkeypatch, tmp_path):
    monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", str(tmp_path))
    ext = SimpleNamespace(
        prefill_writeback_timing=Mock(side_effect=RuntimeError("CUDA failure"))
    )
    with pytest.raises(RuntimeError, match="CUDA failure"):
        unified_kv_mps_worker._dump_writeback_timing(ext)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def owner_recv_worker():
    def make_worker(request_ids=("req",), *, rank=0, conserve=True, demand=True):
        incoming = []
        outgoing = []
        processed = []
        worker = object.__new__(NixlPullConnectorWorker)
        worker.shutdown = lambda: None
        worker.engine_id = "consumer"
        worker.tp_rank = rank
        worker.world_size = 2
        worker._unified_kv_conserve_pool = conserve
        worker._unified_kv_demand_enabled = demand
        worker._pending_owner_recvs = {}
        worker._demand_terminal_timeout_s = 60.0
        worker._demand_terminal_pending = set()
        worker._demand_terminal_deadlines = {}
        worker._demand_terminal_drain_reported = set()
        worker._pending_warm_releases = {}
        worker._recving_transfers = {req_id: [] for req_id in request_ids}
        worker._recving_metadata = {
            req_id: ReqMeta(
                local_block_ids=([index],),
                local_physical_block_ids=([index],),
                tp_size=2,
                remote=RemoteMeta(
                    block_ids=((index,),),
                    host="127.0.0.1",
                    port=5559,
                    engine_id="producer",
                    request_id=f"producer-{req_id}",
                    prefill_request_id=index + 1,
                    request_generation=3,
                ),
            )
            for index, req_id in enumerate(request_ids)
        }
        worker._demand_fetch_requests = dict(worker._recving_metadata)
        worker._failed_recv_reqs = queue.Queue()
        worker.transfer_topo = SimpleNamespace(
            get_engine_info=lambda engine_id: SimpleNamespace(remote_block_size=16),
            block_size_ratio=lambda block_size: 1,
        )
        worker.use_host_buffer = False
        worker.use_mla = True
        worker.enable_heterogeneous_attn_post_process = True
        worker.post_process_device_kv_on_receive_heterogeneous_attn = processed.append
        worker.release_unified_kv_staging = lambda req_ids: None
        worker._sync_device_after_mamba_recv = lambda done, failed: None
        worker._expire_leased_sends = lambda now, done: None
        worker._send_pending_warm_releases = lambda: None
        worker._send_demand_terminal_notifications = lambda: None
        worker._remote_agents = {"producer": {rank: f"producer-rank-{rank}"}}

        def get_new_notifs():
            notifications = list(incoming)
            incoming.clear()
            return {"producer": notifications}

        worker.nixl_wrapper = SimpleNamespace(get_new_notifs=get_new_notifs)
        session = SimpleNamespace(ready=False, rejected=None)

        def mark_ready(**kwargs):
            session.ready = True

        def mark_rejected(reason):
            session.rejected = reason

        session.mark_ready = mark_ready
        session.mark_rejected = mark_rejected
        negotiator = object.__new__(PeerFetchNegotiator)
        negotiator._worker = worker
        negotiator._session = session
        negotiator._session_engine_id = "producer"
        negotiator._pending_registration = {}
        negotiator._refused = {}
        negotiator._conserve_pool = conserve
        negotiator._owner_bind_sent = set()
        negotiator._owner_bound = set()
        negotiator._send = lambda agent, prefix, payload: outgoing.append(
            (agent, prefix, payload)
        )
        worker._peer_fetch_negotiator = negotiator

        def notify(prefix, **payload):
            incoming.append(prefix + msgspec.msgpack.encode(payload))

        def ready():
            notify(
                UKV_GPU_READY,
                producer_engine_id="producer",
                layer_index_by_name={"layer.0": 0},
            )

        def owner_bound(*req_ids):
            notify(
                UKV_GPU_OWNER_BOUND,
                bindings=[
                    {
                        "prefill_request_id": worker._demand_fetch_requests[
                            req_id
                        ].remote.prefill_request_id,
                        "request_generation": 3,
                    }
                    for req_id in req_ids
                ],
            )

        return SimpleNamespace(
            worker=worker,
            negotiator=negotiator,
            outgoing=outgoing,
            processed=processed,
            ready=ready,
            owner_bound=owner_bound,
            notify=notify,
        )

    return make_worker


def test_owner_recv_waits_for_ready_and_owner_bound(owner_recv_worker):
    state = owner_recv_worker()
    worker = state.worker

    assert worker.get_finished() == (set(), set())
    assert worker._recving_transfers == {}
    assert worker._recving_metadata == {}
    assert state.processed == [[0]]
    assert state.outgoing == []
    assert set(worker._pending_owner_recvs) == {"req"}
    deadline = worker._pending_owner_recvs["req"]

    state.ready()
    assert worker.get_finished() == (set(), set())
    assert worker._pending_owner_recvs["req"] == deadline
    assert state.negotiator.session.ready
    assert state.negotiator._owner_bound == set()
    assert state.outgoing[-1] == (
        "producer-rank-0",
        UKV_GPU_OWNER_BIND,
        {
            "consumer_engine_id": "consumer",
            "consumer_tp_rank": 0,
            "consumer_tp_size": 2,
            "bindings": [{"prefill_request_id": 1, "request_generation": 3}],
        },
    )

    state.owner_bound("req")
    assert worker.get_finished() == (set(), {"req"})
    assert worker._pending_owner_recvs == {}
    assert worker.get_finished() == (set(), set())
    assert worker._recving_transfers == {}
    assert worker._recving_metadata == {}
    assert state.processed == [[0]]


def test_owner_recv_delayed_acks_are_independent_per_request_and_rank(
    owner_recv_worker,
):
    states = [owner_recv_worker(("req-a", "req-b"), rank=rank) for rank in range(2)]
    for state in states:
        assert state.worker.get_finished() == (set(), set())
        state.ready()
        assert state.worker.get_finished() == (set(), set())
        assert set(state.worker._pending_owner_recvs) == {"req-a", "req-b"}
        assert state.worker._recving_transfers == {}
        assert state.worker._recving_metadata == {}

    states[0].owner_bound("req-a")
    assert states[0].worker.get_finished() == (set(), {"req-a"})
    assert states[1].worker.get_finished() == (set(), set())
    assert set(states[0].worker._pending_owner_recvs) == {"req-b"}
    assert set(states[1].worker._pending_owner_recvs) == {"req-a", "req-b"}

    states[1].owner_bound("req-b")
    assert states[1].worker.get_finished() == (set(), {"req-b"})
    assert states[0].worker.get_finished() == (set(), set())
    states[0].owner_bound("req-b")
    states[1].owner_bound("req-a")
    assert states[0].worker.get_finished() == (set(), {"req-b"})
    assert states[1].worker.get_finished() == (set(), {"req-a"})

    for rank, state in enumerate(states):
        state.owner_bound("req-a", "req-b")
        assert state.worker.get_finished() == (set(), set())
        assert state.worker._pending_owner_recvs == {}
        assert sorted(state.processed) == [[0], [1]]
        assert all(
            agent == f"producer-rank-{rank}"
            and prefix == UKV_GPU_OWNER_BIND
            and payload["consumer_tp_rank"] == rank
            for agent, prefix, payload in state.outgoing
        )


def test_owner_recv_waits_for_handoff_export_gate(owner_recv_worker):
    # A producer rank whose handoff export still reads answers each bind with
    # no binding; the consumer keeps the request out of decode and re-asks.
    states = [owner_recv_worker(rank=rank) for rank in range(2)]
    for state in states:
        assert state.worker.get_finished() == (set(), set())
        state.ready()
        assert state.worker.get_finished() == (set(), set())
    for _ in range(3):
        for state in states:
            sent = len(state.outgoing)
            state.notify(UKV_GPU_OWNER_BOUND, bindings=[])
            assert state.worker.get_finished() == (set(), set())
            assert set(state.worker._pending_owner_recvs) == {"req"}
            assert state.outgoing[sent:] == [
                (
                    f"producer-rank-{state.worker.tp_rank}",
                    UKV_GPU_OWNER_BIND,
                    {
                        "consumer_engine_id": "consumer",
                        "consumer_tp_rank": state.worker.tp_rank,
                        "consumer_tp_size": 2,
                        "bindings": [
                            {"prefill_request_id": 1, "request_generation": 3}
                        ],
                    },
                )
            ]
    # Rank 0's export finished first; rank 1 still waits for its own.
    states[0].owner_bound("req")
    assert states[0].worker.get_finished() == (set(), {"req"})
    assert states[1].worker.get_finished() == (set(), set())
    assert set(states[1].worker._pending_owner_recvs) == {"req"}
    states[1].owner_bound("req")
    assert states[1].worker.get_finished() == (set(), {"req"})
    assert all(state.processed == [[0]] for state in states)


@pytest.mark.parametrize("conserve,demand", [(False, True), (True, False)])
def test_owner_recv_disabled_gate_passes_through(owner_recv_worker, conserve, demand):
    state = owner_recv_worker(conserve=conserve, demand=demand)
    assert state.worker.get_finished() == (set(), {"req"})
    assert state.worker.get_finished() == (set(), set())
    assert state.worker._pending_owner_recvs == {}
    assert state.outgoing == []
    assert state.processed == [[0]]


def test_owner_recv_non_demand_request_passes_through(owner_recv_worker):
    state = owner_recv_worker()
    state.worker._demand_fetch_requests.clear()
    assert state.worker.get_finished() == (set(), {"req"})
    assert state.worker.get_finished() == (set(), set())
    assert state.worker._pending_owner_recvs == {}
    assert state.outgoing == []
    assert state.processed == [[0]]


def test_owner_recv_failed_queue_bypasses_gate(owner_recv_worker):
    state = owner_recv_worker()
    worker = state.worker
    worker._pending_owner_recvs["req"] = float("inf")
    worker._failed_recv_reqs.put("req")

    assert worker.get_finished() == (set(), {"req"})
    assert worker._pending_owner_recvs == {}
    assert worker._recving_transfers == {}
    assert worker._recving_metadata == {}
    assert worker.get_finished() == (set(), set())
    assert state.processed == []
    assert state.outgoing == []


def test_owner_recv_aborted_pending_clears_gate(owner_recv_worker):
    state = owner_recv_worker()
    worker = state.worker
    assert worker.get_finished() == (set(), set())
    state.ready()
    assert worker.get_finished() == (set(), set())
    sent_before_abort = len(state.outgoing)

    assert worker.get_finished({"req"}) == (set(), {"req"})
    assert worker._pending_owner_recvs == {}
    assert len(state.outgoing) == sent_before_abort
    state.owner_bound("req")
    assert worker.get_finished() == (set(), set())
    assert state.processed == [[0]]


def test_owner_recv_allows_copy_engine_cold_start(owner_recv_worker, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker

    clock = [1000.0]
    monkeypatch.setattr(pull_worker.time, "monotonic", lambda: clock[0])
    state = owner_recv_worker()
    state.worker._demand_terminal_timeout_s = 30.0
    assert state.worker.get_finished() == (set(), set())
    clock[0] += 31.0
    assert state.worker.get_finished() == (set(), set())
    state.ready()
    assert state.worker.get_finished() == (set(), set())
    state.owner_bound("req")
    assert state.worker.get_finished() == (set(), {"req"})


def test_owner_recv_timeout_never_reports_unbound_request(owner_recv_worker):
    state = owner_recv_worker()
    assert state.worker.get_finished() == (set(), set())
    state.worker._pending_owner_recvs["req"] = float("-inf")
    with pytest.raises(RuntimeError, match="owner binding timed out.*req"):
        state.worker.get_finished()
    assert state.worker._recving_transfers == {}
    assert state.worker._recving_metadata == {}
    assert state.processed == [[0]]


def test_owner_recv_rejected_session_fails_without_reporting_ready(owner_recv_worker):
    state = owner_recv_worker()
    assert state.worker.get_finished() == (set(), set())
    state.notify(
        UKV_GPU_REJECT,
        producer_engine_id="producer",
        reason="owner session unavailable",
    )
    with pytest.raises(RuntimeError, match="owner session unavailable"):
        state.worker.get_finished()
    assert state.processed == [[0]]
    assert state.outgoing == []


def test_owner_recv_wrong_producer_does_not_accept_existing_binding(owner_recv_worker):
    state = owner_recv_worker()
    state.negotiator._session_engine_id = "other-producer"
    state.negotiator._owner_bound.add(1)
    state.ready()
    with pytest.raises(RuntimeError, match="different producer"):
        state.worker.get_finished()
    assert state.outgoing == []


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
            return "DONE"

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
    backend._arena = SimpleNamespace(capacity_pages=128)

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
    worker.shutdown = lambda: None
    worker._peer_fetch_negotiator = None
    worker._pending_warm_releases = {}
    worker._warm_release_sent = set()
    worker._warm_ack_owner_conflicts = set()
    worker.world_size = 4
    worker._demand_terminal_pending = {"local-req"}
    worker._demand_terminal_notified = {}
    worker._demand_terminal_deadlines = {}
    worker._demand_terminal_drain_reported = set()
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


def test_initial_handoff_release_covers_full_window_and_partial_pages():
    worker = SimpleNamespace(
        engine_id="consumer",
        tp_rank=0,
        world_size=1,
        _unified_kv_conserve_pool=False,
        _peer_fetch_negotiator=object(),
        _pending_warm_releases={},
    )
    meta = ReqMeta(
        local_block_ids=(),
        local_physical_block_ids=(),
        tp_size=1,
        remote=RemoteMeta(
            block_ids=((10, 11), (20, 21), (30, 31)),
            host="127.0.0.1",
            port=5559,
            engine_id="producer",
            request_id="producer-req",
            prefill_request_id=7,
            request_generation=3,
        ),
        static_warm_transfers=(
            StaticWarmTransferSpec(
                request_id="req",
                layer_name="csa",
                namespace_id=0,
                logical_page_ids=(0,),
                source_block_ids=(10,),
                target_block_ids=(40,),
                storage_page_size=16,
                transfer_mode="partial",
            ),
            StaticWarmTransferSpec(
                request_id="req",
                layer_name="indexer",
                namespace_id=1,
                logical_page_ids=(0, 1),
                source_block_ids=(20, 21),
                target_block_ids=(50, 51),
                storage_page_size=64,
                transfer_mode="full",
            ),
            StaticWarmTransferSpec(
                request_id="req",
                layer_name="window",
                namespace_id=2,
                logical_page_ids=(1,),
                source_block_ids=(31,),
                target_block_ids=(60,),
                storage_page_size=64,
                transfer_mode="window",
            ),
        ),
        request_generation=3,
        handoff_epoch=3,
    )

    NixlPullConnectorWorker._queue_initial_handoff_release(worker, "local-req", meta)

    payload = worker._pending_warm_releases["local-req"]
    assert payload["pages_by_group"] == {0: (0,), 1: (0, 1), 2: (1,)}
    assert payload["decode_owned_pages_by_group"] == {0: (0,)}

    from vllm.v1.unified_kv.warm_pins import release_warm_pins

    release_warm_pins("local-req")


def test_initial_handoff_without_peer_fetch_retains_partial_pages():
    worker = SimpleNamespace(
        engine_id="consumer",
        tp_rank=0,
        world_size=1,
        _unified_kv_conserve_pool=False,
        _peer_fetch_negotiator=None,
        _pending_warm_releases={},
    )
    meta = ReqMeta(
        local_block_ids=(),
        local_physical_block_ids=(),
        tp_size=1,
        remote=RemoteMeta(
            block_ids=((10,), (20,)),
            host="127.0.0.1",
            port=5559,
            engine_id="producer",
            request_id="producer-req",
            prefill_request_id=7,
        ),
        static_warm_transfers=(
            StaticWarmTransferSpec(
                request_id="req",
                layer_name="csa",
                namespace_id=0,
                logical_page_ids=(0,),
                source_block_ids=(10,),
                target_block_ids=(30,),
                storage_page_size=16,
                transfer_mode="partial",
            ),
            StaticWarmTransferSpec(
                request_id="req",
                layer_name="window",
                namespace_id=1,
                logical_page_ids=(0,),
                source_block_ids=(20,),
                target_block_ids=(40,),
                storage_page_size=64,
                transfer_mode="window",
            ),
        ),
    )

    NixlPullConnectorWorker._queue_initial_handoff_release(worker, "local-req", meta)

    payload = worker._pending_warm_releases["local-req"]
    assert payload["pages_by_group"] == {1: (0,)}
    assert payload["decode_owned_pages_by_group"] == {}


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


def test_nixl_worker_binds_commands_drains_results_and_advances_step(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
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


def test_nixl_worker_rejects_victim_commands(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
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


class _PieceWrapper:
    def __init__(self, fail_transfer=False):
        self.posted: list[tuple[list[int], list[int]]] = []
        self.states: dict[int, str] = {}
        self.released: list[int] = []
        self.fail_transfer = fail_transfer

    def make_prepped_xfer(self, op, local, local_ids, remote, remote_ids, notif_msg):
        self.posted.append((list(local_ids), list(remote_ids)))
        handle = len(self.posted)
        self.states[handle] = "PROC"
        return handle

    def transfer(self, handle):
        if self.fail_transfer:
            raise RuntimeError("post failed")

    def check_xfer_state(self, handle):
        return self.states[handle]

    def get_xfer_telemetry(self, handle):
        return {}

    def release_xfer_handle(self, handle):
        self.released.append(handle)


def _piece_worker(wrapper, pending):
    from collections import defaultdict

    worker = object.__new__(NixlPullConnectorWorker)
    worker.nixl_wrapper = wrapper
    worker._pending_warm_posts = pending
    worker._recving_transfers = defaultdict(list)
    worker._recving_metadata = {}
    worker._is_hma_required = False
    worker._invalid_block_ids = queue.Queue()
    worker._failed_recv_reqs = queue.Queue()
    worker._log_failure = lambda **kwargs: None
    worker._peer_fetch_negotiator = None
    worker.xfer_stats = SimpleNamespace(
        record_transfer=lambda telemetry: None,
        record_failed_transfer=lambda: None,
    )
    return worker


def test_static_warm_read_is_done_only_after_its_last_piece_lands():
    from collections import deque

    wrapper = _PieceWrapper()
    worker = _piece_worker(
        wrapper, {"req": (500, 600, deque([([1], [11]), ([2], [12])]))}
    )
    worker._recving_transfers["req"].append(0)
    wrapper.states[0] = "DONE"

    assert worker._pop_done_transfers(worker._recving_transfers) == set()
    assert wrapper.released == [0]
    worker._post_warm_piece()
    wrapper.states[1] = "DONE"
    assert worker._pop_done_transfers(worker._recving_transfers) == set()
    assert wrapper.released == [0, 1]
    worker._post_warm_piece()
    assert wrapper.posted == [([1], [11]), ([2], [12])]
    assert "req" not in worker._pending_warm_posts
    assert worker._pop_done_transfers(worker._recving_transfers) == set()
    wrapper.states[2] = "DONE"
    assert worker._pop_done_transfers(worker._recving_transfers) == {"req"}
    assert sorted(wrapper.released) == [0, 1, 2]


def test_failed_static_warm_read_posts_no_further_pieces():
    from collections import deque

    wrapper = _PieceWrapper()
    worker = _piece_worker(
        wrapper,
        {
            "bad": (500, 600, deque([([1], [11])])),
            "good": (500, 600, deque([([2], [12])])),
        },
    )
    worker._handle_failed_transfer("bad", None)
    assert worker._failed_recv_reqs.get_nowait() == "bad"
    worker._post_warm_piece()
    assert wrapper.posted == [([2], [12])]

    failing = _PieceWrapper(fail_transfer=True)
    worker = _piece_worker(failing, {"req": (500, 600, deque([([1], [11])] * 2))})
    worker._post_warm_piece()
    assert worker._failed_recv_reqs.get_nowait() == "req"
    assert "req" not in worker._pending_warm_posts


def test_slack_point_posts_pieces_within_its_budget(monkeypatch):
    from collections import deque

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker
    from vllm.v1.unified_kv import host_slack

    def pending():
        return {
            "a": (500, 600, deque([([1], [11]), ([2], [12])])),
            "b": (500, 600, deque([([3], [13])])),
        }

    monkeypatch.setattr(pull_worker, "_WARM_SLACK_BUDGET_MS", 0.0)
    wrapper = _PieceWrapper()
    worker = _piece_worker(wrapper, pending())
    worker._post_warm_slack()
    assert wrapper.posted == [([1], [11])]

    monkeypatch.setattr(pull_worker, "_WARM_SLACK_BUDGET_MS", 1e6)
    wrapper = _PieceWrapper()
    worker = _piece_worker(wrapper, pending())
    host_slack.register_host_slack_task(worker._post_warm_slack)
    worker._post_warm_slack()
    assert wrapper.posted == [([1], [11]), ([2], [12])]
    worker._post_warm_slack()
    assert wrapper.posted == [([1], [11]), ([2], [12]), ([3], [13])]
    assert not worker._pending_warm_posts
    worker._post_warm_slack()
    assert worker._post_warm_slack not in host_slack._tasks


def _read_done_worker(notifications):
    worker = object.__new__(NixlPullConnectorWorker)
    worker.transfer_topo = SimpleNamespace(tp_ratio=lambda num_consumers: 1)
    worker.world_size = 1
    worker._peer_fetch_negotiator = None
    worker._reqs_to_send = {"req": 0.0}
    worker._reqs_to_process = {"req"}
    worker.consumer_notification_counts_by_req = {"req": 0}
    worker.nixl_wrapper = SimpleNamespace(
        get_new_notifs=lambda: (
            {"consumer": [notifications.pop()]} if notifications else {}
        )
    )
    return worker


def test_reads_seen_between_steps_are_reported_once_at_the_next():
    notifications = [b"req:1"]
    worker = _read_done_worker(notifications)

    worker._stash_new_notifs()

    assert not notifications
    assert "req" not in worker._reqs_to_send
    assert worker._get_new_notifs() == {"req"}
    assert worker._get_new_notifs() == set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA stream")
def test_producer_polls_notifications_until_the_step_gpu_work_ends():
    notifications = [b"req:1"]
    worker = _read_done_worker(notifications)
    torch.cuda._sleep(50_000_000)

    worker._poll_notifs_until_gpu_idle()

    assert torch.cuda.current_stream().query()
    assert worker._get_new_notifs() == {"req"}


def test_static_warm_read_whole_frame_group_coalescing_and_fallback(monkeypatch):
    from collections import defaultdict

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker

    calls: list[tuple[int, list[int], int, list[int]]] = []

    class _RecordingWrapper:
        def make_prepped_xfer(self, op, lh, lids, rh, rids, notif_msg=""):
            calls.append((lh, list(lids), rh, list(rids)))
            return len(calls)

        def transfer(self, handle):
            pass

    worker = object.__new__(NixlPullConnectorWorker)
    worker._peer_fetch_negotiator = None
    worker._archive = None
    worker.world_size = 4
    worker.tp_rank = 0
    worker.block_size = 256
    worker.transfer_topo = SimpleNamespace(
        get_engine_info=lambda eid: SimpleNamespace(remote_tp_size=4)
    )
    worker.local_packed_layer_xfer_handle = 100
    worker.remote_packed_layer_xfer_handles = {"engP": {0: 200}}
    worker.src_xfer_handles_by_block_size = {256: 900}
    worker.dst_xfer_side_handles = {"engP": {0: 999}}
    worker._packed_stride_matches = {"engP": True}
    reg_g0_a = SimpleNamespace(
        region_ordinal=0,
        num_blocks=1000,
        layer_offset_bytes=0,
        frame_stride_bytes=157248,
    )
    reg_g0_b = SimpleNamespace(
        region_ordinal=1,
        num_blocks=1000,
        layer_offset_bytes=8640,
        frame_stride_bytes=157248,
    )
    reg_csa = SimpleNamespace(
        region_ordinal=2,
        num_blocks=1000,
        layer_offset_bytes=0,
        frame_stride_bytes=157248,
    )
    worker.local_packed_layer_regions = {
        "l0": reg_g0_a,
        "l1": reg_g0_b,
        "csa2": reg_csa,
    }
    worker.remote_packed_layer_regions = {
        "engP": {0: {"l0": reg_g0_a, "l1": reg_g0_b, "csa2": reg_csa}}
    }
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["l0", "l1"]),
            SimpleNamespace(layer_names=["csa2"]),
        ]
    )
    worker._recving_transfers = defaultdict(list)
    worker._pending_warm_posts = None
    worker._pending_warm_releases = {}
    worker.engine_id = "engD"
    worker.nixl_wrapper = _RecordingWrapper()

    meta = SimpleNamespace(
        remote=SimpleNamespace(engine_id="engP", request_id="r1", prefill_request_id=0),
        request_generation=0,
        handoff_epoch=0,
        static_warm_transfers=(
            SimpleNamespace(
                namespace_id=0,
                transfer_mode="full",
                source_block_ids=(10, 11, 12),
                target_block_ids=(50, 51, 52),
                logical_page_ids=(0, 1, 2),
            ),
            SimpleNamespace(
                namespace_id=1,
                transfer_mode="partial",
                source_block_ids=(20, 21),
                target_block_ids=(60, 61),
                logical_page_ids=(0, 4),
            ),
        ),
    )

    monkeypatch.setattr(pull_worker, "_WARM_WHOLE_FRAME_GROUPS", True)
    monkeypatch.setattr(pull_worker, "_WARM_READ_CHUNK", 2)
    worker._read_static_warm_blocks("req1", meta)
    assert calls == [(900, [50, 51], 999, [10, 11])]
    worker._post_warm_piece()
    worker._post_warm_piece()
    assert calls == [
        (900, [50, 51], 999, [10, 11]),
        (900, [52], 999, [12]),
        (100, [2060, 2061], 200, [2020, 2021]),
    ]
    assert not worker._pending_warm_posts

    # Fallback when packed strides differ: must expand per-layer descriptors.
    worker._packed_stride_matches = {"engP": False}
    calls.clear()
    monkeypatch.setattr(pull_worker, "_WARM_READ_CHUNK", 0)
    worker._read_static_warm_blocks("req2", meta)
    assert calls == [
        (
            100,
            [50, 51, 52, 1050, 1051, 1052, 2060, 2061],
            200,
            [10, 11, 12, 1010, 1011, 1012, 2020, 2021],
        )
    ]


def test_nixl_agent_config_disables_prog_thread_for_consumer_by_default(
    monkeypatch,
):
    from vllm.config import KVTransferConfig

    monkeypatch.delenv("VLLM_NIXL_ENABLE_PROG_THREAD", raising=False)
    seen: list[dict] = []

    def fake_agent_config(**kwargs):
        seen.append(kwargs)
        return kwargs

    consumer_cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer")
    producer_cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_producer")
    both_cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")

    c_res = NixlBaseConnectorWorker._build_nixl_agent_config(
        consumer_cfg, ["UCX"], fake_agent_config
    )
    p_res = NixlBaseConnectorWorker._build_nixl_agent_config(
        producer_cfg, ["UCX"], fake_agent_config
    )
    b_res = NixlBaseConnectorWorker._build_nixl_agent_config(
        both_cfg, ["UCX"], fake_agent_config
    )

    assert c_res["enable_prog_thread"] is False
    assert c_res["num_threads"] == 0
    assert p_res["enable_prog_thread"] is True
    assert p_res["num_threads"] == 4
    assert b_res["enable_prog_thread"] is True

    # Explicit extra_config override works in both directions.
    consumer_opt_in = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"enable_prog_thread": True, "num_threads": 2},
    )
    opt_res = NixlBaseConnectorWorker._build_nixl_agent_config(
        consumer_opt_in, ["UCX"], fake_agent_config
    )
    assert opt_res["enable_prog_thread"] is True
    assert opt_res["num_threads"] == 2

    # Environment variable override takes precedence.
    monkeypatch.setenv("VLLM_NIXL_ENABLE_PROG_THREAD", "0")
    assert (
        NixlBaseConnectorWorker._build_nixl_agent_config(
            producer_cfg, ["UCX"], fake_agent_config
        )["enable_prog_thread"]
        is False
    )
    monkeypatch.setenv("VLLM_NIXL_ENABLE_PROG_THREAD", "1")
    assert (
        NixlBaseConnectorWorker._build_nixl_agent_config(
            consumer_cfg, ["UCX"], fake_agent_config
        )["enable_prog_thread"]
        is True
    )


def test_nixl_consumer_config_real_two_gpu_ucx_read_and_notif(monkeypatch):
    """End-to-end two-GPU NIXL UCX check using consumer's prog_thread=False config."""
    import importlib
    import os
    import subprocess
    import sys

    if torch.version.cuda is None or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA GPUs are required")
    try:
        importlib.import_module("nixl._api")
    except (ImportError, OSError) as exc:
        pytest.skip(f"NIXL dependencies are unavailable: {exc}")

    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[4])
    script = f"""
import sys
sys.path.insert(0, {repo_root!r})
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

torch.cuda.set_device(0)
src = torch.arange(2048 * 1024, dtype=torch.int32, device="cuda:0").view(torch.uint8)
torch.cuda.set_device(1)
dst = torch.zeros_like(src, device="cuda:1")
torch.cuda.synchronize()

p_cfg = NixlBaseConnectorWorker._build_nixl_agent_config(
    KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_producer"),
    ["UCX"],
    nixl_agent_config,
)
d_cfg = NixlBaseConnectorWorker._build_nixl_agent_config(
    KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer"),
    ["UCX"],
    nixl_agent_config,
)
assert p_cfg.enable_pthread is True and p_cfg.num_threads == 4
assert d_cfg.enable_pthread is False and d_cfg.num_threads == 0

p_agent = NixlWrapper("unit-prod", p_cfg)
d_agent = NixlWrapper("unit-cons", d_cfg)
p_agent.register_memory(
    p_agent.get_reg_descs([(src.data_ptr(), src.numel(), 0, "")], "VRAM"),
    backends=["UCX"],
)
d_agent.register_memory(
    d_agent.get_reg_descs([(dst.data_ptr(), dst.numel(), 1, "")], "VRAM"),
    backends=["UCX"],
)
p_name = d_agent.add_remote_agent(p_agent.get_agent_metadata())
d_name = p_agent.add_remote_agent(d_agent.get_agent_metadata())

stride = 4096
n_blk = src.numel() // stride
loc_regions = [(dst.data_ptr() + i * stride, stride, 1) for i in range(n_blk)]
rem_regions = [(src.data_ptr() + i * stride, stride, 0) for i in range(n_blk)]
lh = d_agent.prep_xfer_dlist(
    "NIXL_INIT_AGENT",
    d_agent.get_xfer_descs(loc_regions, "VRAM"),
)
rh = d_agent.prep_xfer_dlist(
    p_name,
    d_agent.get_xfer_descs(rem_regions, "VRAM"),
)

# Exercise both >1024 composite pool batch and <=1024 shared-worker tail batch.
for count in (1536, 256):
    ids = list(range(count))
    h = d_agent.make_prepped_xfer("READ", lh, ids, rh, ids, notif_msg=b"done")
    assert d_agent.transfer(h) in ("PROC", "DONE")
    while (st := d_agent.check_xfer_state(h)) == "PROC":
        pass
    assert st == "DONE"
    d_agent.release_xfer_handle(h)

p_agent.send_notif(d_name, b"warm_ack")
while not any(d_agent.get_new_notifs().values()):
    pass
assert torch.equal(src[: 1536 * stride].cpu(), dst[: 1536 * stride].cpu())
"""
    env = {
        **os.environ,
        "PYTHONPATH": (
            f"{repo_root}:{os.environ['PYTHONPATH']}"
            if os.environ.get("PYTHONPATH")
            else repo_root
        ),
        "NIXL_BACKEND": "UCX",
        "UNIFIED_KV_CONSERVE_POOL": "0",
    }
    env.pop("VLLM_NIXL_ENABLE_PROG_THREAD", None)
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_nixl_agent_config_keeps_prog_thread_off_when_bg_pull_thread_on(monkeypatch):
    from vllm.config import KVTransferConfig

    monkeypatch.delenv("VLLM_NIXL_ENABLE_PROG_THREAD", raising=False)
    monkeypatch.setenv("UNIFIED_KV_NIXL_BG_PULL_THREAD", "1")

    consumer_cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer")
    res = NixlBaseConnectorWorker._build_nixl_agent_config(
        consumer_cfg, ["UCX"], lambda **kwargs: kwargs
    )
    assert res["enable_prog_thread"] is False
    assert res["num_threads"] == 0


def test_bg_warm_pull_thread_completes_and_handles_cancellation(monkeypatch):
    import time
    from collections import defaultdict

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker

    monkeypatch.setattr(pull_worker, "_WARM_READ_CHUNK", 2)
    monkeypatch.setattr(pull_worker, "_WARM_MAX_INFLIGHT_HANDLES", 2)

    wrapper = _PieceWrapper()
    worker = _piece_worker(wrapper, None)
    worker._nixl_lock = pull_worker.threading.RLock()
    worker._bg_warm_inflight = {"req_ok", "req_cancel"}
    worker._recving_transfers = defaultdict(list, {"req_ok": [], "req_cancel": []})
    bg = pull_worker._NixlWarmPullThread(worker)
    worker._bg_warm_pull = bg
    try:
        bg.submit("req_ok", 500, [1, 2, 3, 4, 5], 600, [11, 12, 13, 14, 15])
        bg.submit("req_cancel", 500, [21, 22, 23, 24], 600, [31, 32, 33, 34])

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with worker._nixl_lock:
                if len(wrapper.posted) >= 2:
                    break
            time.sleep(0.002)
        assert len(wrapper.posted) == 2

        bg.cancel("req_cancel")
        worker._bg_warm_inflight.discard("req_cancel")
        worker._recving_transfers.pop("req_cancel", None)

        done: set[str] = set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and "req_ok" not in done:
            with worker._nixl_lock:
                for h in list(wrapper.states):
                    wrapper.states[h] = "DONE"
            done |= worker._pop_done_transfers(worker._recving_transfers)
            time.sleep(0.002)

        assert done == {"req_ok"}
        assert "req_ok" not in worker._recving_transfers
        assert wrapper.posted == [
            ([1, 2], [11, 12]),
            ([3, 4], [13, 14]),
            ([5], [15]),
        ]
    finally:
        bg.shutdown()
        worker._bg_warm_pull = None


def test_bg_warm_pull_thread_defers_c4a_must_wait_until_swap_ready(monkeypatch):
    import time
    from collections import defaultdict

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker
    from vllm.v1.unified_kv import host_slack

    monkeypatch.setattr(pull_worker, "_NIXL_BG_PULL_THREAD", True)
    monkeypatch.setattr(pull_worker, "_WARM_WHOLE_FRAME_GROUPS", True)
    monkeypatch.setattr(pull_worker, "_WARM_FRAME_CHUNK", 2)
    monkeypatch.setattr(pull_worker, "_WARM_READ_CHUNK", 2)
    monkeypatch.setattr(pull_worker, "_WARM_MAX_INFLIGHT_HANDLES", 2)

    wrapper = _PieceWrapper()
    worker = _piece_worker(wrapper, None)
    worker._nixl_lock = pull_worker.threading.RLock()
    worker._archive = None
    worker.world_size = 4
    worker.tp_rank = 0
    worker.block_size = 256
    worker.engine_id = "engD"
    worker.transfer_topo = SimpleNamespace(
        get_engine_info=lambda eid: SimpleNamespace(remote_tp_size=4)
    )
    worker.local_packed_layer_xfer_handle = 100
    worker.remote_packed_layer_xfer_handles = {"engP": {0: 200}}
    worker.src_xfer_handles_by_block_size = {256: 900}
    worker.dst_xfer_side_handles = {"engP": {0: 999}}
    worker._packed_stride_matches = {"engP": True}
    reg_g0 = SimpleNamespace(
        region_ordinal=0,
        num_blocks=1000,
        layer_offset_bytes=0,
        frame_stride_bytes=157248,
    )
    reg_c4a = SimpleNamespace(
        region_ordinal=1,
        num_blocks=1000,
        layer_offset_bytes=8640,
        frame_stride_bytes=157248,
    )
    worker.local_packed_layer_regions = {"l0": reg_g0, "csa": reg_c4a}
    worker.remote_packed_layer_regions = {"engP": {0: {"l0": reg_g0, "csa": reg_c4a}}}
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["l0"]),
            SimpleNamespace(layer_names=["csa"]),
        ]
    )
    worker._recving_transfers = defaultdict(list)
    worker._pending_warm_releases = {}
    swap_ready = [False]
    worker._is_producer_c4a_swap_ready = lambda eid, r, pfid: swap_ready[0]

    meta = SimpleNamespace(
        remote=SimpleNamespace(engine_id="engP", request_id="r1", prefill_request_id=7),
        request_generation=0,
        handoff_epoch=0,
        c4a_swap_pending=True,
        static_warm_transfers=(
            SimpleNamespace(
                namespace_id=0,
                transfer_mode="full",
                source_block_ids=(10, 11, 12),
                target_block_ids=(50, 51, 52),
                logical_page_ids=(0, 1, 2),
            ),
            SimpleNamespace(
                namespace_id=1,
                transfer_mode="partial",
                source_block_ids=(20, 21),
                target_block_ids=(60, 61),
                logical_page_ids=(0, 4),
            ),
        ),
    )

    try:
        worker._read_static_warm_blocks("req_c4a", meta)
        assert "req_c4a" in worker._pending_c4a_swap_reads

        # Wave 1 (Group 0 frames [50,51] and [52]) runs immediately, while C4A
        # partial pieces [1060, 1061] MUST NOT be posted before swap_ready!
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with worker._nixl_lock:
                for h in list(wrapper.states):
                    wrapper.states[h] = "DONE"
                if len(wrapper.posted) >= 2:
                    break
            time.sleep(0.002)

        time.sleep(0.01)
        assert wrapper.posted == [([50, 51], [10, 11]), ([52], [12])]
        assert worker._pop_done_transfers(worker._recving_transfers) == set()
        assert "req_c4a" in worker._recving_transfers

        # Flip producer C4A swap ready; next _pop_done_transfers promotes Wave 2.
        swap_ready[0] = True
        done: set[str] = set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and "req_c4a" not in done:
            with worker._nixl_lock:
                for h in list(wrapper.states):
                    wrapper.states[h] = "DONE"
            done |= worker._pop_done_transfers(worker._recving_transfers)
            time.sleep(0.002)

        assert done == {"req_c4a"}
        assert "req_c4a" not in worker._recving_transfers
        assert wrapper.posted == [
            ([50, 51], [10, 11]),
            ([52], [12]),
            ([1060, 1061], [1020, 1021]),
        ]
    finally:
        host_slack.unregister_host_slack_task(worker._post_warm_slack)
        if worker._bg_warm_pull is not None:
            worker._bg_warm_pull.shutdown()
            worker._bg_warm_pull = None


def test_bg_warm_pull_thread_submit_build_off_thread_with_c4a_barrier(monkeypatch):
    """Verify WP-D2: _read_static_warm_blocks with _NIXL_BG_BUILD_DESCS=True
    builds descriptors off-thread and enforces c4a_must_wait two-wave barrier."""
    import time
    from collections import defaultdict

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker
    from vllm.v1.unified_kv import warm_pins

    monkeypatch.setattr(pull_worker, "_NIXL_BG_PULL_THREAD", True)
    monkeypatch.setattr(pull_worker, "_NIXL_BG_BUILD_DESCS", True)
    monkeypatch.setattr(pull_worker, "_WARM_WHOLE_FRAME_GROUPS", True)
    monkeypatch.setattr(pull_worker, "_WARM_FRAME_CHUNK", 2)
    monkeypatch.setattr(pull_worker, "_WARM_READ_CHUNK", 2)
    monkeypatch.setattr(pull_worker, "_WARM_MAX_INFLIGHT_HANDLES", 2)

    wrapper = _PieceWrapper()
    worker = _piece_worker(wrapper, None)
    worker._nixl_lock = pull_worker.threading.RLock()
    worker._c4a_shm_lock = pull_worker.threading.Lock()
    worker._archive = None
    worker._peer_fetch_negotiator = SimpleNamespace(shutdown=lambda: None)
    worker.world_size = 4
    worker.tp_rank = 0
    worker.block_size = 256
    worker.engine_id = "engD"
    worker.transfer_topo = SimpleNamespace(
        get_engine_info=lambda eid: SimpleNamespace(remote_tp_size=4)
    )
    worker.local_packed_layer_xfer_handle = 100
    worker.remote_packed_layer_xfer_handles = {"engP": {0: 200}}
    worker.src_xfer_handles_by_block_size = {256: 900}
    worker.dst_xfer_side_handles = {"engP": {0: 999}}
    worker._packed_stride_matches = {"engP": True}
    reg_g0 = SimpleNamespace(
        region_ordinal=0,
        num_blocks=1000,
        layer_offset_bytes=0,
        frame_stride_bytes=157248,
    )
    reg_c4a = SimpleNamespace(
        region_ordinal=1,
        num_blocks=1000,
        layer_offset_bytes=8640,
        frame_stride_bytes=157248,
    )
    worker.local_packed_layer_regions = {"l0": reg_g0, "csa": reg_c4a}
    worker.remote_packed_layer_regions = {"engP": {0: {"l0": reg_g0, "csa": reg_c4a}}}
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["l0"]),
            SimpleNamespace(layer_names=["csa"]),
        ]
    )
    worker._recving_transfers = defaultdict(list)
    worker._pending_warm_releases = {}
    swap_ready = [False]
    worker._is_producer_c4a_swap_ready = lambda eid, r, pfid: swap_ready[0]

    meta = SimpleNamespace(
        remote=SimpleNamespace(engine_id="engP", request_id="r2", prefill_request_id=8),
        request_generation=3,
        handoff_epoch=1,
        c4a_swap_pending=True,
        static_warm_transfers=(
            SimpleNamespace(
                namespace_id=0,
                transfer_mode="full",
                source_block_ids=(10, 11, 12),
                target_block_ids=(50, 51, 52),
                logical_page_ids=(0, 1, 2),
            ),
            SimpleNamespace(
                namespace_id=1,
                transfer_mode="partial",
                source_block_ids=(20, 21),
                target_block_ids=(60, 61),
                logical_page_ids=(0, 4),
            ),
        ),
    )

    try:
        worker._read_static_warm_blocks("req_bg_build", meta)
        assert warm_pins.warm_pin_groups(1).get(("req_bg_build", 3)) == (0, 4)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with worker._nixl_lock:
                for h in list(wrapper.states):
                    wrapper.states[h] = "DONE"
                if len(wrapper.posted) >= 2:
                    break
            time.sleep(0.002)

        time.sleep(0.01)
        assert wrapper.posted == [([50, 51], [10, 11]), ([52], [12])]
        assert worker._pop_done_transfers(worker._recving_transfers) == set()

        swap_ready[0] = True
        done: set[str] = set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and "req_bg_build" not in done:
            with worker._nixl_lock:
                for h in list(wrapper.states):
                    wrapper.states[h] = "DONE"
            done |= worker._pop_done_transfers(worker._recving_transfers)
            time.sleep(0.002)

        assert done == {"req_bg_build"}
        assert wrapper.posted == [
            ([50, 51], [10, 11]),
            ([52], [12]),
            ([1060, 1061], [1020, 1021]),
        ]
    finally:
        warm_pins.release_warm_pins("req_bg_build")
        if worker._bg_warm_pull is not None:
            worker._bg_warm_pull.shutdown()
            worker._bg_warm_pull = None


def test_decode_trimmed_prompt_ids_and_o1_condense(monkeypatch):
    """Verify WP-D1 & WP-D3: Scheduler trims NewRequestData prompt_token_ids
    only under strict safety guards, and InputBatch add_request / condense /
    swap_states preserve exact tail prompt + output token IDs in O(1)."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    sched = object.__new__(Scheduler)
    sched._can_trim_decode_prompt_ids = True

    long_prompt = list(range(100, 100 + 4096))
    req_safe = SimpleNamespace(
        request_id="r_safe",
        prompt_token_ids=long_prompt,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.6, max_tokens=32),
        pooling_params=None,
        num_computed_tokens=4095,
        lora_request=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        request_generation=2,
    )
    nrd = sched._make_new_request_data(req_safe, ([1, 2],))
    assert nrd.prompt_token_ids == [100 + 4095]
    assert nrd.prompt_token_ids_offset == 4095

    # Repetition penalty != 1.0 must disable trimming
    req_pen = SimpleNamespace(
        **{
            **req_safe.__dict__,
            "request_id": "r_pen",
            "sampling_params": SamplingParams(repetition_penalty=1.1, max_tokens=32),
        }
    )
    nrd_pen = sched._make_new_request_data(req_pen, ([3, 4],))
    assert nrd_pen.prompt_token_ids == long_prompt
    assert nrd_pen.prompt_token_ids_offset == 0

    # InputBatch add_request + condense + swap_states verification
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch = InputBatch(
        max_num_reqs=8,
        max_model_len=8192,
        max_num_batched_tokens=64,
        device=dev,
        vocab_size=32000,
        block_sizes=[256],
        kernel_block_sizes=[256],
        logitsprocs=LogitsProcessors(),
    )

    st0 = CachedRequestState(
        req_id="r0_short",
        prompt_token_ids=[999],
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.6, max_tokens=16),
        generator=None,
        block_ids=([10] * 16,),
        num_computed_tokens=4095,
        output_token_ids=[5001, 5002],
        prompt_token_ids_offset=4095,
    )
    st1 = CachedRequestState(
        req_id="r1_steady",
        prompt_token_ids=nrd.prompt_token_ids,
        mm_features=[],
        sampling_params=nrd.sampling_params,
        generator=None,
        block_ids=([20] * 17,),
        num_computed_tokens=4095,
        output_token_ids=[6001, 6002, 6003],
        prompt_token_ids_offset=nrd.prompt_token_ids_offset,
    )
    assert st1.num_prompt_tokens == 4096
    assert st1.num_tokens == 4099
    assert st1.get_token_id(4095) == 100 + 4095
    assert st1.get_token_id(4096) == 6001
    assert st1.get_token_id(4098) == 6003

    batch.add_request(st0)
    batch.add_request(st1)
    assert int(batch.num_prompt_tokens[1]) == 4096
    assert int(batch.token_ids_cpu[1, 4095]) == 100 + 4095
    assert list(batch.token_ids_cpu[1, 4096:4099]) == [6001, 6002, 6003]

    # Remove r0_short and condense r1_steady into row 0 in O(1)
    batch.remove_request("r0_short")
    batch.condense()
    assert batch.req_ids == ["r1_steady"]
    assert int(batch.num_prompt_tokens[0]) == 4096
    assert int(batch.prompt_token_ids_offset_cpu[0]) == 4095
    assert int(batch.token_ids_cpu[0, 4095]) == 100 + 4095
    assert list(batch.token_ids_cpu[0, 4096:4099]) == [6001, 6002, 6003]
    assert list(batch.is_token_ids[0, 4095:4099]) == [True, True, True, True]


def test_unified_kv_rows_stable_allows_pure_append_and_blocks_condense_or_reorder():
    """Verify WP-D4: _unified_kv_rows_stable stays True when newly admitted
    single-token handoffs append strictly at the end of InputBatch without
    row removals or reorder_batch_threshold splits, and returns False otherwise."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    runner = object.__new__(GPUModelRunner)
    runner._pp_phase_batches = ()
    runner.reorder_batch_threshold = 1
    runner.requests = {"r0": object(), "r1": object()}
    runner.input_batch = SimpleNamespace(
        req_id_to_index={"r0": 0, "r1": 1},
        batch_update_builder=SimpleNamespace(has_removed=lambda: False),
    )

    def _sched_out(**overrides):
        base = dict(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            request_error_ids=set(),
            scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
            ukv_swap_out_cmds={},
            ukv_swap_in_cmds={},
            scheduled_new_reqs=[SimpleNamespace(req_id="r_new")],
            num_scheduled_tokens={"r0": 3, "r1": 3, "r_new": 1},
            scheduled_spec_decode_tokens={"r0": [10, 11], "r1": [12, 13]},
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Pure append of 1-token handoff onto steady MTP decode batch -> stable!
    assert runner._unified_kv_rows_stable(_sched_out()) is True

    # Pending removed slot -> new_req fills gap or condense shifts rows -> False!
    runner.input_batch.batch_update_builder = SimpleNamespace(has_removed=lambda: True)
    assert runner._unified_kv_rows_stable(_sched_out()) is False
    runner.input_batch.batch_update_builder = SimpleNamespace(has_removed=lambda: False)

    # Multi-token prefill new_req exceeding reorder_batch_threshold=1 -> False!
    assert (
        runner._unified_kv_rows_stable(
            _sched_out(num_scheduled_tokens={"r0": 3, "r1": 3, "r_new": 2})
        )
        is False
    )

    # Finished request -> False!
    assert runner._unified_kv_rows_stable(_sched_out(finished_req_ids={"r0"})) is False
