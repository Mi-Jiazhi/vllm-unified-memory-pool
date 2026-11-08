# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified KV under pipeline parallelism, with fake (pp, tp) ranks.

P and D split the layers the same way and pair stage by stage; every block
lifecycle decision needs all PP x TP workers. These tests pin the handshake
addressing, the scheduler's global layer view, the PP x TP quorums and the
per-stage filtering of plans, installs and store keys, all without a GPU.
"""

from __future__ import annotations

import queue
import socket
import threading
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    ChunkedTokenDatabase,
    KeyMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_scheduler import (
    NixlArchiveScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_worker import (
    NixlArchiveWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    NixlAgentMetadata,
    NixlHandshakePayload,
    NixlPackedLayerRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_OWNER_BIND,
    UKV_GPU_OWNER_BOUND,
    UKV_GPU_OWNER_REJECT,
    UKV_GPU_REGISTER,
    UKV_GPU_REJECT,
    UKV_WARM_ACK,
    UKV_WARM_DONE,
    UKV_WARM_REJECT,
)
from vllm.v1.core.kv_cache_utils import (
    _layer_pp_ranks,
    generate_scheduler_kv_cache_config,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.unified_kv.archive import ArchivePlan
from vllm.v1.unified_kv.config import (
    get_unified_kv_config,
    reset_unified_kv_config_cache,
)
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap
from vllm.v1.unified_kv.warm_metadata import (
    UnifiedKVWarmPageWorkerMetadata,
    UnifiedKVWarmRelease,
)

PRODUCER = "producer-engine"
CONSUMER = "consumer-engine"
# Two stages of two layers each; groups 0/1 are per-layer, group 2 spans both.
STAGE_LAYERS = (("layers.0.attn", "layers.1.attn"), ("layers.2.attn", "layers.3.attn"))


def _spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )


def _stage_config(pp_rank: int) -> KVCacheConfig:
    first, second = STAGE_LAYERS[pp_rank]
    # Group g holds layer g of each stage: one block table spans both stages.
    return KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([first], _spec()),
            KVCacheGroupSpec([second], _spec()),
        ],
    )


def _pp2_tp2_configs() -> list[KVCacheConfig]:
    # Worker rank order: (pp0, tp0), (pp0, tp1), (pp1, tp0), (pp1, tp1).
    return [_stage_config(rank // 2) for rank in range(4)]


# --------------------------------------------------------------------------- #
# Scheduler global layer view (§4.2)
# --------------------------------------------------------------------------- #


def test_scheduler_config_lists_every_stage_layers():
    scheduler_config = generate_scheduler_kv_cache_config(_pp2_tp2_configs())

    assert [g.layer_names for g in scheduler_config.kv_cache_groups] == [
        ["layers.0.attn", "layers.2.attn"],
        ["layers.1.attn", "layers.3.attn"],
    ]
    policy = UnifiedKVPolicyMap.from_kv_cache_config(
        get_unified_kv_config({"UNIFIED_KV_CONSERVE_POOL": "0"}), scheduler_config
    )
    assert set(policy.layer_policies) == {
        name for stage in STAGE_LAYERS for name in stage
    }


def test_scheduler_config_is_unchanged_without_pipeline_parallelism():
    configs = [_stage_config(0), _stage_config(0)]
    scheduler_config = generate_scheduler_kv_cache_config(configs)

    assert scheduler_config == configs[0]
    assert scheduler_config.layer_pp_ranks == {}
    assert scheduler_config.group_pp_ranks(1) == (0,)
    assert scheduler_config.pp_layer_split == ""


def _parallel(pp_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size)
    )


def test_layer_pp_ranks_follow_worker_rank_order():
    specs = [{name: _spec() for name in STAGE_LAYERS[rank // 2]} for rank in range(4)]

    assert _layer_pp_ranks(_parallel(2), specs) == {
        "layers.0.attn": 0,
        "layers.1.attn": 0,
        "layers.2.attn": 1,
        "layers.3.attn": 1,
    }
    assert _layer_pp_ranks(_parallel(1), specs) == {}


def test_layer_pp_ranks_fail_closed_on_inconsistent_stages():
    stage0 = {name: _spec() for name in STAGE_LAYERS[0]}
    stage1 = {name: _spec() for name in STAGE_LAYERS[1]}
    with pytest.raises(ValueError, match="hold different KV cache layers"):
        _layer_pp_ranks(_parallel(2), [stage0, stage1, stage1, stage1])
    with pytest.raises(ValueError, match="sits on pipeline stages"):
        _layer_pp_ranks(_parallel(2), [stage0, stage0, stage0, stage0])


def test_layer_split_fingerprint_changes_with_the_split():
    config = _stage_config(0)
    config.layer_pp_ranks = {"a": 0, "b": 0, "c": 1}
    other = _stage_config(0)
    other.layer_pp_ranks = {"a": 0, "b": 1, "c": 1}

    assert config.pp_layer_split
    assert config.pp_layer_split != other.pp_layer_split
    config.kv_cache_group_pp_ranks = ((0, 1), (1,))
    assert config.group_pp_ranks(1) == (1,)


# --------------------------------------------------------------------------- #
# Deployment validation (§4.1)
# --------------------------------------------------------------------------- #


@pytest.fixture
def unified_kv_env(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "consumer")
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


@pytest.mark.parametrize(
    ("backend", "dcp", "match"),
    [
        ("ray", 1, "distributed-executor-backend mp"),
        ("mp", 2, "context parallelism"),
    ],
)
def test_pipeline_parallel_deployment_fails_closed(unified_kv_env, backend, dcp, match):
    from vllm.config import VllmConfig

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            distributed_executor_backend=backend,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=1,
        )
    )
    with pytest.raises(ValueError, match=match):
        VllmConfig._validate_unified_kv_pipeline_parallel(config)
    config.parallel_config.distributed_executor_backend = "mp"
    config.parallel_config.decode_context_parallel_size = 1
    VllmConfig._validate_unified_kv_pipeline_parallel(config)


# --------------------------------------------------------------------------- #
# NIXL handshake addressing (§4.3)
# --------------------------------------------------------------------------- #


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _agent_metadata(pp_rank: int, *, pp_size: int = 2, split: str = "split") -> bytes:
    return msgspec.msgpack.encode(
        NixlAgentMetadata(
            engine_id=PRODUCER,
            agent_metadata=b"agent",
            kv_caches_base_addr=[0],
            device_id=0,
            num_blocks=8,
            block_lens=[64],
            kv_cache_layout="HND",
            block_size=16,
            ssm_sizes=(0, 0),
            attn_backend_name="test",
            physical_blocks_per_logical_kv_block=1,
            pp_rank=pp_rank,
            pp_size=pp_size,
            pp_layer_split=split,
        )
    )


def _payload(pp_rank: int, **kwargs: Any) -> NixlHandshakePayload:
    return NixlHandshakePayload(
        compatibility_hash="hash",
        agent_metadata_bytes=_agent_metadata(pp_rank, **kwargs),
    )


@pytest.fixture
def listener():
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._nixl_handshake_listener_t = None
    scheduler._stop_event = threading.Event()
    scheduler.side_channel_host = "127.0.0.1"
    scheduler.side_channel_port = _free_port()
    scheduler.set_xfer_handshake_metadata_pp_aware(
        {(0, 0): _payload(0), (1, 0): _payload(1)}
    )
    yield scheduler
    scheduler.shutdown()


def _query(port: int, message: tuple) -> bytes:
    context = zmq.Context()
    sock = context.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 5000)
    sock.connect(f"tcp://127.0.0.1:{port}")
    try:
        sock.send(msgspec.msgpack.encode(message))
        return sock.recv()
    finally:
        sock.close(linger=0)
        context.term()


def test_listener_serves_each_stage_and_refuses_unknown_workers(listener):
    encoder = msgspec.msgpack.Encoder()
    port = listener.side_channel_port

    assert _query(port, (GET_META_MSG, 1, 0)) == encoder.encode(_payload(1))
    # A single-stage peer still asks with the two-field form.
    assert _query(port, (GET_META_MSG, 0)) == encoder.encode(_payload(0))
    assert _query(port, (GET_META_MSG, 2, 0)) == b""


def test_single_stage_metadata_is_served_as_stage_zero():
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    seen = {}
    scheduler.set_xfer_handshake_metadata_pp_aware = seen.update
    NixlBaseConnectorScheduler.set_xfer_handshake_metadata(scheduler, {3: "meta"})
    assert seen == {(0, 3): "meta"}


def _handshake_worker(pp_rank: int, *, pp_size: int = 2) -> NixlBaseConnectorWorker:
    worker = object.__new__(NixlBaseConnectorWorker)
    worker.use_host_buffer = True
    worker.transfer_topo = SimpleNamespace(handshake_target_ranks=lambda size: [0])
    worker.compat_hash = "hash"
    worker.enforce_compat_hash = True
    worker.pp_rank, worker.pp_size, worker.pp_layer_split = pp_rank, pp_size, "split"
    worker.added = []

    def add_remote_agent(metadata, rank, size):
        worker.added.append((metadata.pp_rank, rank))
        return f"agent-pp{metadata.pp_rank}"

    worker.add_remote_agent = add_remote_agent
    return worker


def test_consumer_handshakes_with_its_own_stage_only(listener):
    worker = _handshake_worker(1)

    agents = worker._nixl_handshake(
        "127.0.0.1", listener.side_channel_port, 1, PRODUCER
    )

    assert agents == {0: "agent-pp1"}
    assert worker.added == [(1, 0)]


def test_handshake_fails_closed_on_missing_stage(listener):
    worker = _handshake_worker(2, pp_size=3)
    with pytest.raises(RuntimeError, match="no worker at pipeline stage 2"):
        worker._nixl_handshake("127.0.0.1", listener.side_channel_port, 1, PRODUCER)


def test_deliberate_cross_stage_pairing_is_refused(listener, monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_DEBUG_CROSS_PP_PAIRING", "1")
    worker = _handshake_worker(0)
    with pytest.raises(RuntimeError, match="pipeline layout mismatch"):
        worker._nixl_handshake("127.0.0.1", listener.side_channel_port, 1, PRODUCER)
    assert worker.added == []


@pytest.mark.parametrize(
    ("pp_rank", "pp_size", "split"),
    [(1, 2, "split"), (0, 1, ""), (0, 2, "other-split")],
)
def test_remote_pipeline_layout_must_match(pp_rank, pp_size, split):
    worker = _handshake_worker(0)
    metadata = msgspec.msgpack.decode(
        _agent_metadata(pp_rank, pp_size=pp_size, split=split), type=NixlAgentMetadata
    )
    with pytest.raises(RuntimeError, match="pipeline layout mismatch"):
        worker._validate_remote_pipeline_stage(metadata)


def test_pp_aware_metadata_is_accepted_by_store_connector_only():
    metadata = {(0, 0): object(), (1, 0): object()}
    MooncakeStoreConnector.set_xfer_handshake_metadata_pp_aware(object(), metadata)
    connector = SimpleNamespace(set_xfer_handshake_metadata=lambda meta: None)
    with pytest.raises(ValueError, match="pp_rank > 0"):
        KVConnectorBase_V1.set_xfer_handshake_metadata_pp_aware(connector, metadata)


def test_consumer_refuses_a_producer_with_another_pipeline_layout():
    worker = object.__new__(NixlPullConnectorWorker)
    worker.pp_rank, worker.pp_size, worker.pp_layer_split = 0, 2, "split"
    failed = []
    worker._recving_metadata = {}
    worker._log_failure = lambda **kwargs: failed.append(kwargs["failure_type"])
    worker._handle_failed_transfer = lambda req_id, handle: failed.append(req_id)
    worker._refresh_unified_kv_lease_exempt = lambda metadata: None
    worker._logical_to_kernel_block_ids = lambda block_ids: block_ids
    worker._ready_requests = queue.Queue()
    meta = SimpleNamespace(
        local_block_ids=([1],),
        remote=SimpleNamespace(engine_id=PRODUCER, block_ids=((1,),)),
        pp_size=1,
        pp_layer_split="",
    )
    metadata = SimpleNamespace(
        unified_kv_archive_commands=(),
        reqs_to_recv={"req": meta},
        reqs_in_batch=(),
        reqs_not_processed=(),
        reqs_to_send={},
        heartbeat_by_engine={},
    )
    worker._archive = None
    worker._reqs_to_process = set()
    worker._reqs_to_send = {}
    worker._send_heartbeats = lambda metadata: None
    worker._step_peer_fetch = lambda metadata: None
    worker._read_blocks_for_req = lambda req_id, meta: failed.append("read")

    worker.start_load_kv(metadata)

    assert failed == ["pipeline_layout_mismatch", "req"]


# --------------------------------------------------------------------------- #
# Completion aggregation (§4.3): every (pp, tp) worker must report
# --------------------------------------------------------------------------- #


def _sending(req_ids: set[str]) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_connector_output=KVConnectorOutput(finished_sending=req_ids or None),
    )


def test_finished_sending_waits_for_every_pipeline_worker():
    aggregator = KVOutputAggregator(expected_finished_count=4)
    # Stage 0 (ranks 0, 1) reports in one step, stage 1 (ranks 2, 3) later;
    # a worker with nothing to report still sends its connector output.
    first = aggregator.aggregate(
        [_sending({"r"}), _sending({"r"}), _sending(set()), _sending(set())]
    )
    assert first.kv_connector_output.finished_sending is None
    second = aggregator.aggregate(
        [_sending(set()), _sending(set()), _sending({"r"}), _sending({"r"})]
    )
    assert second.kv_connector_output.finished_sending == {"r"}


# --------------------------------------------------------------------------- #
# Warm release quorum (§4.4)
# --------------------------------------------------------------------------- #


def _release(**overrides: Any) -> UnifiedKVWarmRelease:
    values: dict[str, Any] = dict(
        request_id="req",
        prefill_request_id=7,
        request_generation=1,
        handoff_epoch=1,
        consumer_engine_id=CONSUMER,
        consumer_tp_rank=0,
        expected_tp_size=4,
        pages_by_group={0: (0, 1)},
        expected_world_size=8,
    )
    values.update(overrides)
    return UnifiedKVWarmRelease(**values)


def _release_scheduler() -> NixlBaseConnectorScheduler:
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._last_worker_meta = None
    scheduler._pending_unified_kv_warm_releases = {}
    scheduler._unified_kv_warm_release_ranks = {}
    scheduler._pending_unified_kv_swapped_blocks = set()
    scheduler._unified_kv_swapped_ring_overflowed = False
    scheduler._unified_kv_warm_candidates = {}
    scheduler._c4a_permute_specs = {}
    scheduler._c4a_permute_digests = {}
    scheduler._c4a_permute_conflicts = set()
    return scheduler


def _report(scheduler, ranks: list[int], release, expected: int) -> tuple:
    meta = None
    for rank in ranks:
        one = UnifiedKVWarmPageWorkerMetadata.from_candidates(
            {}, releases=(release,), worker_ranks=(rank,), expected_workers=expected
        )
        meta = one if meta is None else meta.aggregate(one)
    scheduler.update_connector_worker_meta(meta)
    return scheduler.take_unified_kv_warm_releases()


@pytest.mark.parametrize(
    "first_ranks",
    [[0, 1, 2, 3], [0, 1, 4, 5], [4, 5, 6, 7]],
    ids=["stage0", "mixed", "stage1"],
)
def test_warm_release_needs_every_pp_tp_worker(first_ranks):
    scheduler = _release_scheduler()
    release = _release()

    assert _report(scheduler, first_ranks, release, expected=8) == ()
    rest = sorted(set(range(8)) - set(first_ranks))
    assert _report(scheduler, rest, release, expected=8) == (release,)


def test_tp_rank_quorum_would_release_while_a_stage_still_copies():
    """Counterexample: ranks keyed by TP rank collapse the two stages.

    With PP2 x TP4 each stage's workers report TP ranks 0..3, so the four
    reports of stage 0 alone satisfy a TP-size quorum while stage 1's
    consumer workers may still be reading the pages.
    """
    legacy = _release(expected_world_size=0)
    assert legacy.expected_world_size == 4
    scheduler = _release_scheduler()
    assert _report(scheduler, [0, 1, 2, 3], legacy, expected=4) == (legacy,)

    scheduler = _release_scheduler()
    assert _report(scheduler, [0, 1, 2, 3], _release(), expected=8) == ()


# --------------------------------------------------------------------------- #
# Peer fetch identity and per-stage installs (§4.4)
# --------------------------------------------------------------------------- #

_CONSERVE_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "producer",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    "UNIFIED_KV_CONSERVE_POOL": "1",
}


@pytest.fixture
def conserve_env(monkeypatch):
    for key, value in _CONSERVE_ENV.items():
        monkeypatch.setenv(key, value)
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


class _FakeNixl:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, dict[str, Any]]] = []

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        for prefix in (
            UKV_GPU_OWNER_BOUND,
            UKV_GPU_OWNER_REJECT,
            UKV_GPU_REJECT,
            UKV_WARM_ACK,
            UKV_WARM_REJECT,
        ):
            if notif_msg.startswith(prefix):
                payload = msgspec.msgpack.decode(notif_msg[len(prefix) :])
                self.sent.append((prefix, payload))
                return
        raise AssertionError(f"unexpected notification {notif_msg!r}")


class _FakeHost:
    ready = True
    consumer_engine_id = CONSUMER

    def __init__(self) -> None:
        self.installs: list[tuple[int, Any]] = []
        self.marks: list[tuple[int, tuple[int, ...], int]] = []

    def install_request(self, request_id, block_ids, generation=0, layer_rows=None):
        self.installs.append((request_id, layer_rows))
        return 0

    def mark_pages_decode(self, request_id, pages, layer_index=-1, timeout=None):
        self.marks.append((request_id, tuple(pages), layer_index))
        return len(pages)

    def mark_layers_decode(self, request_id, marks, timeout=None):
        return sum(
            self.mark_pages_decode(request_id, pages, layer, timeout)
            for layer, pages in marks
            if pages
        )


def _region(name: str, ordinal: int) -> NixlPackedLayerRegion:
    return NixlPackedLayerRegion(
        layer_name=name,
        namespace_id=ordinal,
        region_ordinal=ordinal,
        payload_bytes=9344,
        slot_bytes=9792,
        frame_stride_bytes=9792 * 2,
        layer_offset_bytes=9792 * ordinal,
        num_blocks=8,
    )


class _StageWorker:
    """Producer worker (pp_rank, tp 0 of 1) holding one stage's two layers."""

    world_size = 1
    tp_rank = 0
    device_id = 0

    def __init__(self, pp_rank: int) -> None:
        self.engine_id = PRODUCER
        self.pp_rank, self.pp_size = pp_rank, 2
        self.nixl_wrapper = _FakeNixl()
        self._remote_agents = {CONSUMER: {0: "agent"}}
        first, second = STAGE_LAYERS[pp_rank]
        self.kv_cache_config = _stage_config(pp_rank)
        # DeepSeek V4 C4A main caches at 16-row storage pages.
        c4a = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            compress_ratio=4,
            model_version="deepseek_v4",
        )
        self._layer_specs = {name: c4a for name in (first, second)}
        self.local_packed_layer_regions = {
            first: _region(first, 0),
            second: _region(second, 1),
        }
        self.kv_caches_base_addr = {PRODUCER: {0: [4096]}}
        self.releases: list[dict[str, Any]] = []

    def record_unified_kv_warm_release(self, **kwargs: Any) -> None:
        self.releases.append(kwargs)


def _negotiator(pp_rank: int) -> tuple[PeerFetchNegotiator, _StageWorker, _FakeHost]:
    worker = _StageWorker(pp_rank)
    negotiator = PeerFetchNegotiator(worker)
    host = _FakeHost()
    negotiator._hosts[CONSUMER] = host
    return negotiator, worker, host


def _consumer(pp_rank: int, **payload: Any) -> dict[str, Any]:
    return {
        "consumer_engine_id": CONSUMER,
        "consumer_tp_rank": 0,
        "consumer_tp_size": 1,
        "consumer_pp_rank": pp_rank,
        "consumer_pp_size": 2,
        **payload,
    }


def _encode(prefix: bytes, payload: dict[str, Any]) -> bytes:
    return prefix + msgspec.msgpack.encode(payload)


def test_owner_binding_from_another_stage_is_rejected(conserve_env):
    negotiator, worker, _ = _negotiator(0)
    negotiator._page_table[7] = ((1, 2), (3, 4))
    bindings = [{"prefill_request_id": 7, "request_generation": 1}]

    negotiator._handle_owner_bind(
        _encode(UKV_GPU_OWNER_BIND, _consumer(1, bindings=bindings))
    )
    assert worker.nixl_wrapper.sent[-1][0] == UKV_GPU_OWNER_REJECT
    assert 7 not in negotiator._request_owners

    negotiator._handle_owner_bind(
        _encode(UKV_GPU_OWNER_BIND, _consumer(0, bindings=bindings))
    )
    assert worker.nixl_wrapper.sent[-1][0] == UKV_GPU_OWNER_BOUND
    # Engine-wide worker rank of (pp 0, tp 0) of a TP1 consumer.
    assert negotiator._request_owners[7] == (CONSUMER, 0, 1)


def test_stage_one_owner_is_keyed_by_its_engine_wide_rank(conserve_env):
    negotiator, worker, _ = _negotiator(1)
    negotiator._page_table[7] = ((1, 2), (3, 4))
    negotiator._handle_owner_bind(
        _encode(
            UKV_GPU_OWNER_BIND,
            _consumer(1, bindings=[{"prefill_request_id": 7, "request_generation": 1}]),
        )
    )
    assert worker.nixl_wrapper.sent[-1][0] == UKV_GPU_OWNER_BOUND
    assert negotiator._request_owners[7] == (CONSUMER, 1, 1)


def test_registration_from_another_stage_is_rejected(conserve_env):
    negotiator, worker, _ = _negotiator(1)
    negotiator._handle_register(_encode(UKV_GPU_REGISTER, _consumer(0)))
    prefix, payload = worker.nixl_wrapper.sent[-1]
    assert prefix == UKV_GPU_REJECT
    assert "pipeline stage 0 of 2" in payload["reason"]


def test_installs_carry_only_this_stage_layers(conserve_env):
    for pp_rank in (0, 1):
        negotiator, _, host = _negotiator(pp_rank)
        # The scheduler's rows name every group; group g is layer g of each
        # stage here, so each stage installs the same rows for its own pair.
        negotiator._install_rows(host, 7, ((1, 2), (5, 6)), 1)
        assert host.installs == [(7, [[1, 2], [5, 6]])]


def _warm_done(pp_rank: int, **overrides: Any) -> bytes:
    payload = _consumer(
        pp_rank,
        expected_tp_size=1,
        expected_world_size=2,
        prefill_request_id=7,
        request_generation=1,
        handoff_epoch=1,
        producer_request_id="req",
        pages_by_group={0: (1,), 1: (1,)},
    )
    payload.pop("consumer_tp_size")
    payload.update(overrides)
    return _encode(UKV_WARM_DONE, payload)


def test_warm_completion_records_the_pp_tp_quorum(conserve_env):
    negotiator, worker, host = _negotiator(1)
    negotiator._request_owners[7] = (CONSUMER, 1, 1)
    negotiator._request_generations[7] = 1

    negotiator._handle_warm_done(_warm_done(1))

    assert worker.nixl_wrapper.sent[-1][0] == UKV_WARM_ACK
    assert worker.releases[0]["expected_world_size"] == 2
    assert host.marks == [(7, (1,), 0), (7, (1,), 1)]


@pytest.mark.parametrize(
    "overrides",
    [{"consumer_pp_rank": 0}, {"expected_world_size": 1}],
    ids=["other-stage", "tp-only-quorum"],
)
def test_warm_completion_from_wrong_identity_is_rejected(conserve_env, overrides):
    negotiator, worker, host = _negotiator(1)
    negotiator._request_owners[7] = (CONSUMER, 1, 1)
    negotiator._handle_warm_done(_warm_done(1, **overrides))
    assert worker.nixl_wrapper.sent[-1][0] == UKV_WARM_REJECT
    assert worker.releases == [] and host.marks == []


def test_worker_stuck_in_a_collective_exits_after_its_parent(monkeypatch):
    """A stage whose peer stage faulted mid-step blocks in a collective that
    signals cannot interrupt; once the parent is gone it must still exit."""
    from vllm.v1.executor import multiproc_executor

    alarms: list[int] = []
    monkeypatch.setattr(multiproc_executor.signal, "alarm", alarms.append)

    class _ClosedPipe:
        def recv(self):
            raise EOFError

    shutdown = threading.Event()
    proc = SimpleNamespace(rpc_broadcast_mq=None, worker_response_mq=None)
    multiproc_executor.WorkerProc.monitor_death_pipe(proc, _ClosedPipe(), shutdown)
    pause = threading.Event()
    for _ in range(500):
        if alarms:
            break
        pause.wait(0.01)

    assert shutdown.is_set()
    timeout = multiproc_executor.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
    assert alarms == [max(1, int(timeout))]


def test_debug_host_identity_tells_stages_apart(monkeypatch):
    from vllm.v1.unified_kv import peer_fetch

    plain = peer_fetch.local_host_identity()
    monkeypatch.setenv("UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP", "1")
    identities = []
    for pp_rank in (0, 1):
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_pp_group",
            lambda rank=pp_rank: SimpleNamespace(rank_in_group=rank),
        )
        identities.append(peer_fetch.local_host_identity())
    assert identities == [f"{plain}#pp0", f"{plain}#pp1"]


# --------------------------------------------------------------------------- #
# Archive / restore (§4.5)
# --------------------------------------------------------------------------- #


def _plan(pp_rank: int, tp_rank: int = 0, **overrides: Any) -> ArchivePlan:
    values: dict[str, Any] = dict(
        archive_id="a",
        producer_request_id="p",
        consumer_request_id="c",
        prefill_request_id=7,
        request_generation=1,
        consumer_generation=1,
        handoff_epoch=1,
        producer_engine_id=PRODUCER,
        consumer_engine_id=CONSUMER,
        tp_size=2,
        tp_rank=tp_rank,
        num_tokens=16,
        num_prompt_tokens=16,
        token_ids=(),
        block_hashes=(),
        hash_block_size=1,
        hash_fingerprint="restore",
        pages=(),
        kind="restore",
        pp_rank=pp_rank,
    )
    values.update(overrides)
    return ArchivePlan(**values)


def test_archive_plan_rank_spans_pipeline_stages():
    plan = _plan(1, 1)
    assert plan.worker_rank == 3
    assert ArchivePlan.from_wire(plan.to_wire()) == plan


def test_group_representative_is_the_first_layer_of_this_stage():
    plan = _plan(1, group_layers=(("layers.0.attn", "layers.2.attn", "layers.3.attn"),))
    assert plan.representatives()["layers.3.attn"] == "layers.0.attn"
    assert plan.representatives(set(STAGE_LAYERS[1])) == {
        "layers.2.attn": "layers.2.attn",
        "layers.3.attn": "layers.2.attn",
    }


def _archive_scheduler() -> NixlArchiveScheduler:
    owner = SimpleNamespace(
        engine_id=PRODUCER,
        kv_cache_config=_stage_config(0),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2, pipeline_parallel_size=2
            ),
            speculative_config=None,
        ),
    )
    controller = NixlArchiveScheduler(owner)
    controller._enabled = True
    controller.cfg = SimpleNamespace(
        role="producer",
        apc_restore_max_inflight=4,
        archive_max_inflight=4,
    )
    return controller


def _offer(plan: ArchivePlan) -> dict[str, Any]:
    return {
        "kind": "offer",
        "archive_id": plan.archive_id,
        "rank": plan.worker_rank,
        "payload": plan.to_wire(),
    }


def test_restore_waits_for_a_plan_from_every_pp_tp_worker():
    controller = _archive_scheduler()
    prepared = []
    controller._prepare_restore = prepared.append
    controller._manager = SimpleNamespace()

    for pp_rank, tp_rank in ((0, 0), (0, 1), (1, 0)):
        controller._receive(_offer(_plan(pp_rank, tp_rank)))
    txn = controller._transactions["a"]
    controller._advance_transaction(txn)
    assert prepared == [] and not txn.cancelled
    assert sorted(txn.plans) == [0, 1, 2]

    controller._receive(_offer(_plan(1, 1)))
    controller._advance_transaction(txn)
    assert prepared == [txn]


def test_archive_event_rank_must_match_the_plan_stage():
    controller = _archive_scheduler()
    event = _offer(_plan(1, 0))
    event["rank"] = 0
    controller._receive(event)
    assert controller._commands[-1]["reason"] == "invalid_plan"
    assert "a" not in controller._transactions


def test_generated_token_archive_is_refused_under_pipeline_parallelism():
    controller = _archive_scheduler()
    controller._manager = SimpleNamespace(use_eagle=False)
    controller.owner.vllm_config.parallel_config.decode_context_parallel_size = 1
    request = SimpleNamespace(
        lora_request=None,
        mm_features=None,
        prompt_embeds=None,
        prompt_token_ids=[1],
        resumable=False,
        spec_token_ids=None,
        num_output_placeholders=0,
    )
    assert controller._unsupported(request) is None
    assert controller._start_archive(request, ([],), {}) == "pipeline_parallel_archive"


def test_consumer_restore_offers_only_this_stage_layers():
    worker = object.__new__(NixlPullConnectorWorker)
    worker.pp_rank, worker.pp_size, worker.tp_rank, worker.world_size = 1, 2, 0, 1
    worker.kv_cache_config = _stage_config(1)
    worker._archive_peer_restore = {PRODUCER: {0: True}}
    spec = dict(
        _plan(1).to_wire(),
        restore_layers={name: 16 for stage in STAGE_LAYERS for name in stage},
        scheduler_blocks=((1, 2), (3, 4)),
        num_prompt_tokens=32,
    )
    spec.pop("pp_rank")

    plan = worker._plan_unified_kv_restore(spec, ((1, 2), (3, 4)))

    assert plan.pp_rank == 1
    assert {page.layer_name for page in plan.pages} == set(STAGE_LAYERS[1])


def test_producer_restore_plans_only_this_stage_layers():
    worker = SimpleNamespace(
        pp_rank=1,
        pp_size=2,
        tp_rank=0,
        world_size=1,
        local_packed_layer_regions={name: None for name in STAGE_LAYERS[1]},
        _peer_fetch_negotiator=SimpleNamespace(
            request_rows=lambda request_id: {name: [5, 6] for name in STAGE_LAYERS[1]}
        ),
    )
    archive = NixlArchiveWorker(worker)
    homes = {name: (5, 6) for stage in STAGE_LAYERS for name in stage}

    moves, writes, _ = archive._restore_plan(_plan(1), homes, held={})

    assert moves == [] and writes == {}


# --------------------------------------------------------------------------- #
# Mooncake store (§4.6)
# --------------------------------------------------------------------------- #


def test_store_key_unchanged_without_pipeline_parallelism():
    db = ChunkedTokenDatabase(KeyMetadata("m", 0, 0, 0, 0), block_size=16)
    assert db.key_for(b"\x01") == "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0@01"


def test_group_without_local_layers_puts_and_gets_nothing():
    db = ChunkedTokenDatabase(KeyMetadata("m", 0, 0, 0, 1), block_size=16)
    db.set_layer_slices([])
    assert not db.holds_layers
    assert list(db.process_tokens(32, [b"\x01", b"\x02"])) == []
    db.set_layer_slices([(0, 64, 32)])
    assert len(list(db.process_tokens(32, [b"\x01", b"\x02"]))) == 2


def _store_worker(group_pp_ranks):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        MooncakeStoreWorker,
    )

    worker = object.__new__(MooncakeStoreWorker)
    worker.tp_size, worker.num_kv_head = 2, 1
    worker.pcp_size = worker.dcp_size = 1
    worker.pp_size = 2
    config = _stage_config(0)
    config.kv_cache_group_pp_ranks = group_pp_ranks
    worker._kv_cache_config = config
    worker.token_dbs = [
        ChunkedTokenDatabase(KeyMetadata("m", 0, 0, 0, 0, group_id=g), block_size=16)
        for g in range(len(group_pp_ranks))
    ]
    worker._init_lookup_key_prefixes()
    return worker


def test_store_lookup_requires_only_the_stages_holding_a_group():
    worker = _store_worker(((0,), (0, 1)))
    assert worker._lookup_key_prefixes == (
        ("m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",),
        (
            "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:1",
            "m@tp_rank:0@pcp0@dcp0@pp_rank:1@group:1",
        ),
    )


def test_store_lookup_counts_each_group_namespaces(monkeypatch):
    import vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker as w

    class _Pool:
        def __init__(self, exists):
            self.exists = exists

    monkeypatch.setattr(w, "ExternalCachedBlockPool", _Pool)
    worker = _store_worker(((1,), (0, 1)))
    worker._first_chunks_exist = lambda token_len, hashes: True
    worker.coord = SimpleNamespace(
        lookup_mask=lambda token_len: [None, None],
        block_hashes_for_spec=lambda hashes, spec: hashes,
        find_longest_cache_hit=lambda hashes, token_len, pool: (
            None,
            16 * sum((g, h) in pool.exists for g, h in ((0, b"\x01"), (1, b"\x01"))),
        ),
    )
    worker._kv_cache_groups = _stage_config(0).kv_cache_groups
    worker._record_kv_connector_operation = lambda *args, **kwargs: None
    # Group 0 lives on stage 1 only: one key; group 1 on both: two keys.
    worker.store = SimpleNamespace(batch_is_exist=lambda keys: [1, 1, 0])

    # Group 1's two keys are 1, 0: only group 0 (one key, stage 1) is present.
    assert worker.lookup(16, [b"\x01"]) == 16
