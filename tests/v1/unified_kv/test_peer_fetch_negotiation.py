# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""§9 negotiation, §13 serial reuse and §14 fallback (§16 IPC/MPS).

Sharing device memory between two processes is only safe after a negotiation:
handles are meaningful for one kernel boot, device ordinals are per-process, and
a layout disagreement corrupts silently rather than failing. The negotiation is
also the only place where "this pairing cannot use the fast path" is still a
cheap answer, because once a request is published the producer owns it. So the
protocol has exactly two terminal answers — accepted, after which every failure
is fatal, or refused, which simply means the ordinary host-mediated transfer
stays in use — and liveness of an accepted engine has to be observable, since a
dead engine cannot be downgraded back to the slow path.

The tests below drive that protocol end to end over a fake notification
transport, so the encode/route/decode path is the real one while both roles live
in this process. Routing and the fallback decisions need no copy engine and
therefore no MPS. The accepted case does: it starts a real MPS client, resolves
real pages out of a real packed pool, and compares staging byte-for-byte, which
is also where the zero-miss and ten-thousand-serial-fetch cases run. Killing
that client is isolated in a subprocess, because a client dying with resident
CTAs is exactly the event whose blast radius is being measured.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlPackedLayerRegion,
    RemoteMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    _REGISTRATION_RETRY_INTERVAL_S,
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_FAULT,
    UKV_GPU_READY,
    UKV_GPU_REGISTER,
    UKV_GPU_REJECT,
    UKV_PEER_FETCH_ABI_VERSION,
)
from vllm.v1.unified_kv.peer_fetch import local_host_identity
from vllm.v1.unified_kv.staging import StagingArenaGeometry, WorkerStagingWorkspace
from vllm.v1.unified_kv.staging_fetch import StagingPageGeometry
from vllm.v1.unified_kv.staging_provider import (
    UnifiedKVStagingProvider,
    _PeerFetchStagingTicket,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# DSV4 page16 geometry, with two layer slots inside one frame so a fetch that
# ignored the negotiated layer ordinal would read the wrong bytes.
BLOCK = 16
PAYLOAD_BYTES = 9344
FRAME_STRIDE_BYTES = 9792
LAYER_OFFSETS = (0, 448)
LAYERS = ("model.layers.0.attn", "model.layers.1.attn")
NUM_BLOCKS = 96
CAPACITY_PAGES = 32
POOL_SEED = 20260810
CANARY = 0x5A

CONSUMER_ENGINE = "consumer-engine"
PRODUCER_ENGINE = "producer-engine"
CONSUMER_AGENT = "consumer-agent-rank0"
PRODUCER_AGENT = "producer-agent-rank0"
PREFILL_REQUEST_ID = 4242
NUM_LOGICAL_PAGES = 24
PLAN_PAGES = (0, 3, 4, 9, 17)
SERIAL_FETCHES = 10_000
SERIAL_CHECK_EVERY = 500
SERIAL_BUDGET_S = 900.0
CHILD_DEATH_SENTINEL = "UKV_MPS_CHILD_DEATH_TERMINAL"


def _mps_is_active() -> bool:
    """Whether a copy engine started here would attach to an MPS server."""
    pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    return bool(pipe) and os.path.exists(os.path.join(pipe, "control"))


requires_mps = pytest.mark.skipif(
    not _mps_is_active(),
    reason="the copy engine must run as an MPS client (§9); set "
    "CUDA_MPS_PIPE_DIRECTORY to a live MPS pipe directory",
)


def _extension():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    return unified_kv_mps_worker.load_extension()


@pytest.fixture(scope="module")
def ext():
    try:
        extension = _extension()
    except RuntimeError as error:
        pytest.skip(str(error))
    torch.accelerator.set_device_index(0)
    return extension


# ---------------------------------------------------------------------------
# Fake notification transport and worker
# ---------------------------------------------------------------------------


class _FakeNixl:
    """Delivers notifications straight into the peer's negotiator.

    The wire format is the real one; only the transport is short-circuited, so a
    reply is observed on the same call stack that sent the request.
    """

    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes]] = []
        self.routes: dict[str, PeerFetchNegotiator] = {}

    def send_notif(self, agent_name: str, *, notif_msg: bytes) -> None:
        self.sent.append((agent_name, notif_msg))
        target = self.routes.get(agent_name)
        if target is not None:
            assert target.handle_notification(notif_msg), (
                f"peer did not claim {notif_msg[:24]!r}"
            )


class _LayerSpec:
    def __init__(self, storage_block_size: int) -> None:
        self.storage_block_size = storage_block_size


class _FakeWorker:
    """The attribute surface ``PeerFetchNegotiator`` reads off a NIXL worker."""

    def __init__(self, *, engine_id: str, device_id: int, nixl: _FakeNixl) -> None:
        self.engine_id = engine_id
        self.tp_rank = 0
        self.world_size = 1
        self.device_id = device_id
        self.nixl_wrapper = nixl
        self.side_channel_host = "127.0.0.1"
        self.side_channel_port = 5555
        self._remote_agents: dict[str, dict[int, str]] = {}
        self._demand_fetch_requests: dict[str, object] = {}
        self.local_packed_layer_regions: dict[str, NixlPackedLayerRegion] = {}
        self.kv_caches_base_addr: dict[str, dict[int, list[int]]] = {}
        self._layer_specs: dict[str, _LayerSpec] = {}
        self.handshakes: list[tuple[str, str, int, int]] = []

    def _ensure_handshake(self, engine_id: str, host: str, port: int, tp_size: int):
        self.handshakes.append((engine_id, host, port, tp_size))
        return None


def _layer_geometries() -> dict[str, StagingPageGeometry]:
    geometry = StagingPageGeometry(
        storage_block_size=BLOCK,
        payload_bytes=PAYLOAD_BYTES,
        source_slot_bytes=FRAME_STRIDE_BYTES,
        destination_slot_bytes=FRAME_STRIDE_BYTES,
    )
    return {layer: geometry for layer in LAYERS}


def _consumer_side(ext, device: int = 0):
    """A consumer negotiator holding a session over a fresh staging pool."""
    nixl = _FakeNixl()
    worker = _FakeWorker(engine_id=CONSUMER_ENGINE, device_id=device, nixl=nixl)
    negotiator = PeerFetchNegotiator(worker)
    staging = torch.full(
        (CAPACITY_PAGES, FRAME_STRIDE_BYTES),
        CANARY,
        dtype=torch.uint8,
        device=f"cuda:{device}",
    )
    session = negotiator.create_session(
        staging.view(-1), _layer_geometries(), namespace_id=0
    )
    assert session is not None, "the consumer session could not be created"
    worker._remote_agents[PRODUCER_ENGINE] = {0: PRODUCER_AGENT}
    return negotiator, worker, nixl, session, staging


def _pool_pattern(num_bytes: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(POOL_SEED)
    return torch.randint(0, 256, (num_bytes,), dtype=torch.uint8, generator=generator)


def _producer_side(ext, device: int = 0):
    """A producer negotiator over a real packed pool it can export."""
    nixl = _FakeNixl()
    worker = _FakeWorker(engine_id=PRODUCER_ENGINE, device_id=device, nixl=nixl)
    negotiator = PeerFetchNegotiator(worker)
    pool_bytes = NUM_BLOCKS * FRAME_STRIDE_BYTES
    pool_ptr = int(ext.alloc_device(pool_bytes, device))
    pattern = _pool_pattern(pool_bytes)
    ext.view_bytes(pool_ptr, pool_bytes, device).copy_(pattern)
    torch.accelerator.synchronize()
    worker.local_packed_layer_regions = {
        layer: NixlPackedLayerRegion(
            layer_name=layer,
            namespace_id=0,
            region_ordinal=ordinal,
            payload_bytes=PAYLOAD_BYTES,
            slot_bytes=PAYLOAD_BYTES,
            frame_stride_bytes=FRAME_STRIDE_BYTES,
            layer_offset_bytes=LAYER_OFFSETS[ordinal],
            num_blocks=NUM_BLOCKS,
        )
        for ordinal, layer in enumerate(LAYERS)
    }
    worker.kv_caches_base_addr = {PRODUCER_ENGINE: {0: [pool_ptr]}}
    worker._layer_specs = {layer: _LayerSpec(BLOCK) for layer in LAYERS}
    worker._remote_agents[CONSUMER_ENGINE] = {0: CONSUMER_AGENT}
    return negotiator, worker, nixl, pool_ptr, pattern


def _pair(consumer_nixl: _FakeNixl, consumer, producer_nixl: _FakeNixl, producer):
    consumer_nixl.routes[PRODUCER_AGENT] = producer
    producer_nixl.routes[CONSUMER_AGENT] = consumer


def _wait_for_reply(nixl: _FakeNixl, timeout_s: float = 120.0) -> tuple[str, bytes]:
    """Wait for the producer's answer to UKV_GPU_REGISTER.

    The engine build runs on a background thread (spawning the MPS client
    takes seconds), so the reply no longer arrives on the registration's call
    stack; only the transport stays synchronous once the answer is sent.
    """
    deadline = time.monotonic() + timeout_s
    while not nixl.sent:
        if time.monotonic() >= deadline:
            raise TimeoutError("producer did not answer UKV_GPU_REGISTER")
        time.sleep(0.05)
    return nixl.sent[-1]


def _ready_notif(layer_index_by_name, **extra) -> bytes:
    payload = {
        "producer_engine_id": PRODUCER_ENGINE,
        "layer_index_by_name": layer_index_by_name,
    }
    payload.update(extra)
    return UKV_GPU_READY + msgspec.msgpack.encode(payload)


def _reject_notif(reason: str) -> bytes:
    return UKV_GPU_REJECT + msgspec.msgpack.encode(
        {"producer_engine_id": PRODUCER_ENGINE, "reason": reason}
    )


# ---------------------------------------------------------------------------
# Fallback plumbing: the provider a negotiated session is installed into
# ---------------------------------------------------------------------------


class _CompletedTicket:
    def wait(self, timeout_s=None):
        pass

    def close(self):
        pass


class _RecordingBackend:
    """Stands in for the host-mediated NIXL fetch and records what it read."""

    def __init__(self) -> None:
        self.pages: list[object] = []
        self.layer_geometries = _layer_geometries()

    def submit_batch(self, pages):
        self.pages.extend(pages)
        return _CompletedTicket()

    def finish_requests(self, finished_req_ids):
        pass


def _provider(session, *, device: torch.device):
    workspace = WorkerStagingWorkspace(
        StagingArenaGeometry(
            capacity_pages=CAPACITY_PAGES,
            page_bytes=FRAME_STRIDE_BYTES,
            storage_block_size=BLOCK,
            required_pages=CAPACITY_PAGES,
            cap_pages=CAPACITY_PAGES,
        ),
        device=device,
    )
    backend = _RecordingBackend()
    provider = UnifiedKVStagingProvider(
        arena=workspace,
        fetch_backend=backend,
        layer_name=LAYERS[0],
        namespace_id=0,
        geometry=backend.layer_geometries[LAYERS[0]],
        retention_enabled=False,
    )
    provider.set_peer_fetch(
        session,
        request_id_lookup=lambda ordinals: torch.tensor(
            [PREFILL_REQUEST_ID] * len(ordinals),
            dtype=torch.int64,
            device=device,
        ),
    )
    return provider, backend


def _submit_one_step(provider, device: torch.device):
    """One decode step: two query rows of one request, each missing one page."""
    topk = torch.full((2, 4), -1, dtype=torch.int32)
    is_remote = torch.zeros((2, 4), dtype=torch.bool)
    for row, index in enumerate((3 * BLOCK + 2, 5 * BLOCK + 7)):
        topk[row, 0] = index
        is_remote[row, 0] = True
    return provider.submit(
        req_ids=torch.zeros(2, dtype=torch.int32, device=device),
        is_valid=torch.ones(2, dtype=torch.bool, device=device),
        topk_indices=topk.to(device),
        is_remote=is_remote.to(device),
        storage_block_size=BLOCK,
        token_request_ids=("ra", "ra"),
    )


# ---------------------------------------------------------------------------
# Notification routing, without a copy engine
# ---------------------------------------------------------------------------


def test_registration_payload_describes_only_the_consumer(ext):
    """§9 step 2: the request carries identity, handles and consumer geometry.

    Nothing in it asserts anything about the producer's machine, because every
    capability gate is only answerable where the engine will run.
    """
    negotiator, worker, nixl, session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert worker.handshakes == [(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)]
        assert len(nixl.sent) == 1
        agent, notif = nixl.sent[0]
        assert agent == PRODUCER_AGENT
        assert notif.startswith(UKV_GPU_REGISTER)
        payload = msgspec.msgpack.decode(notif[len(UKV_GPU_REGISTER) :])
        assert payload["abi_version"] == UKV_PEER_FETCH_ABI_VERSION
        assert payload["host_identity"] == local_host_identity()
        assert payload["decode_gpu_uuid"]
        assert payload["consumer_engine_id"] == CONSUMER_ENGINE
        assert payload["consumer_tp_rank"] == 0
        assert payload["consumer_tp_size"] == 1
        assert payload["payload_bytes"] == PAYLOAD_BYTES
        assert payload["destination_slot_bytes"] == FRAME_STRIDE_BYTES
        assert payload["storage_block_size"] == BLOCK
        assert payload["namespace_id"] == 0
        assert payload["staging_bytes"] == CAPACITY_PAGES * FRAME_STRIDE_BYTES
        for region in ("control", "request", "staging"):
            assert payload[region]["handle"]
            assert payload[region]["offset"] >= 0
        # No producer-side byte geometry crosses the wire: the frame stride and
        # layer offsets describe the producer's allocation and stay there.
        assert "frame_stride_bytes" not in payload
        assert "layer_offsets" not in payload

        # The request is idempotent while an answer is outstanding.
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(nixl.sent) == 1
        assert not session.ready
    finally:
        negotiator.shutdown()


def test_registration_resend_is_rate_limited(ext):
    """The producer answers duplicates idempotently, so resends are cadenced.

    The answer can take seconds (handshake-back plus copy-engine build), so a
    per-step resend only spams the control plane; the consumer resends once
    the outstanding attempt is older than the retry interval.
    """
    negotiator, _worker, nixl, _session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(nixl.sent) == 1
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(nixl.sent) == 1
        # Age the outstanding attempt past the retry interval: the next call
        # resends instead of stalling on a reply that may never arrive.
        negotiator._pending_registration[PRODUCER_ENGINE] -= (
            2 * _REGISTRATION_RETRY_INTERVAL_S
        )
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(nixl.sent) == 2
    finally:
        negotiator.shutdown()


def test_a_reject_arriving_after_ready_is_ignored(ext):
    """§9 steps 7-8: READY arms the fast path; a later REJECT is out of order.

    The producer re-answers a duplicate REGISTER with the same READY, so a
    REJECT that arrives after READY cannot be a genuine answer to a later
    question; treating it as one would tear down a live fast path.
    """
    negotiator, _worker, nixl, session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert not session.ready

        assert negotiator.handle_notification(
            _ready_notif(
                {LAYERS[0]: 0, LAYERS[1]: 1},
                capabilities={"nvlink": True},
                persistent_ctas=4,
                use_tma=True,
            )
        )
        assert session.ready
        assert session.rejected is None
        assert session.capabilities == {"nvlink": True}
        # The engine indexes its layer-offset array by the producer's own
        # ordinals, so the mapping must come from the answer rather than from
        # local enumeration.
        assert session.layer_index(LAYERS[1]) == 1

        assert negotiator.handle_notification(_reject_notif("no MPS pipe"))
        assert session.ready
        assert session.rejected is None
        assert PRODUCER_ENGINE not in negotiator._refused

        assert not negotiator.handle_notification(b"UKV_SOMETHING_ELSE:{}")
    finally:
        negotiator.shutdown()


def test_a_refusal_is_terminal_and_never_reasked(ext):
    """§9 step 8: a refusal before READY retires the pairing for good."""
    negotiator, _worker, nixl, session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert negotiator.handle_notification(_reject_notif("no MPS pipe"))
        assert not session.ready
        assert session.rejected == "no MPS pipe"

        # A refusal cannot change while both processes live, so it is cached and
        # never re-asked, even past the resend interval.
        negotiator._pending_registration.pop(PRODUCER_ENGINE, None)
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(nixl.sent) == 1
    finally:
        negotiator.shutdown()


def test_ready_without_layer_ordinals_is_a_refusal(ext):
    """An empty ordinal table cannot index the engine's layer-offset array."""
    negotiator, _worker, _nixl, session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert negotiator.handle_notification(_ready_notif({}))
        assert not session.ready
        assert session.rejected == "producer reported no layer ordinals"
    finally:
        negotiator.shutdown()


def test_producer_fault_after_ready_is_terminal(ext):
    """§9 step 9: a published fetch cannot be recalled, so no fallback exists."""
    negotiator, _worker, _nixl, session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        fault = UKV_GPU_FAULT + msgspec.msgpack.encode(
            {"producer_engine_id": PRODUCER_ENGINE, "reason": "engine died"}
        )
        with pytest.raises(RuntimeError, match="engine died"):
            negotiator.handle_notification(fault)
        assert not session.ready
    finally:
        negotiator.shutdown()


def test_producer_refuses_a_rank_mismatch(ext):
    """The engine writes one rank's staging, so only that rank may answer."""
    consumer, _consumer_worker, consumer_nixl, session, _staging = _consumer_side(ext)
    producer, producer_worker, producer_nixl, pool_ptr, _pattern = _producer_side(ext)
    _pair(consumer_nixl, consumer, producer_nixl, producer)
    try:
        producer_worker.tp_rank = 1
        consumer.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert len(producer_nixl.sent) == 1
        agent, notif = producer_nixl.sent[0]
        assert agent == CONSUMER_AGENT
        assert notif.startswith(UKV_GPU_REJECT)
        reason = msgspec.msgpack.decode(notif[len(UKV_GPU_REJECT) :])["reason"]
        assert "does not match producer rank" in reason
        assert session.rejected == reason
        assert not session.ready
        assert not producer._hosts
    finally:
        producer.shutdown()
        consumer.shutdown()
        ext.free_device(pool_ptr)


_TOKEN_CAPS = {
    "copy_mode": 9,
    "staging_addressing": "token",
    "row_layout": [16, 576, 8],
}


@pytest.fixture
def plain_consumer_env(monkeypatch):
    """A parseable consumer environment (no pool conservation)."""
    from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


@pytest.mark.parametrize(
    "capabilities",
    [
        {**_TOKEN_CAPS, "copy_mode": 6},
        {**_TOKEN_CAPS, "staging_addressing": "page"},
        {**_TOKEN_CAPS, "row_layout": [64, 656, 0]},
        {"nvlink": True},
    ],
)
def test_token_staging_refuses_an_engine_that_stages_otherwise(
    ext, plain_consumer_env, capabilities
):
    """A token-addressed arena only holds token-addressed rows of DeepSeek V4
    pages: any other engine, or the host path, would overrun it, so the
    pairing fails closed and latches a fault instead of falling back."""
    from vllm.v1.unified_kv.peer_fetch import take_connector_fault

    negotiator, _worker, nixl, session, _staging = _consumer_side(ext)
    session._token_staging = True
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        payload = msgspec.msgpack.decode(nixl.sent[0][1][len(UKV_GPU_REGISTER) :])
        assert payload["staging_addressing"] == "token"
        assert negotiator.handle_notification(
            _ready_notif({LAYERS[0]: 0}, capabilities=capabilities)
        )
        assert not session.ready
        assert "token-addressed staging" in session.rejected
        fault = take_connector_fault()
        assert fault is not None and fault[0] == "staging_addressing"
    finally:
        take_connector_fault()
        negotiator.shutdown()


def test_token_staging_accepts_a_token_addressed_engine(ext, plain_consumer_env):
    negotiator, _worker, _nixl, session, _staging = _consumer_side(ext)
    session._token_staging = True
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert negotiator.handle_notification(
            _ready_notif({LAYERS[0]: 0}, capabilities=_TOKEN_CAPS)
        )
        assert session.ready
        assert session.row_masks and session.token_rows
        assert not session.supports_fused_publish
    finally:
        negotiator.shutdown()


def test_producer_refuses_token_staging_without_the_row_engine(ext, monkeypatch):
    """The producer refuses before starting an engine that would copy pages
    into a consumer arena sized for rows."""
    from vllm.v1.unified_kv import peer_fetch
    from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

    monkeypatch.setenv("UNIFIED_KV_PEER_FETCH_COPY_MODE", "6")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    pool_ptr = int(ext.alloc_device(NUM_BLOCKS * FRAME_STRIDE_BYTES, 0))
    host = peer_fetch.PeerFetchProducerHost(
        prefill_device=0, consumer_engine_id=CONSUMER_ENGINE
    )
    layout = peer_fetch.PeerFetchPackedLayout(
        pointer=pool_ptr,
        total_bytes=NUM_BLOCKS * FRAME_STRIDE_BYTES,
        frame_stride_bytes=FRAME_STRIDE_BYTES,
        payload_bytes=PAYLOAD_BYTES,
        storage_block_size=BLOCK,
        layer_offsets=(0,),
        layer_index_by_name={LAYERS[0]: 0},
        row_layout=peer_fetch.ROW_LAYOUT_DSV4,
    )
    try:
        with pytest.raises(peer_fetch.PeerFetchRejected, match="copy_mode 6"):
            host.start(
                {"staging_addressing": "token", "use_tma": True},
                decode_device=0,
                layout=layout,
                capabilities={},
            )
        assert not host.ready
    finally:
        reset_unified_kv_config_cache()
        ext.free_device(pool_ptr)


def test_resolve_request_ids_refuses_a_batch_it_cannot_describe(ext):
    """§14: one compact request resolves against exactly one producer table."""
    negotiator, worker, _nixl, _session, _staging = _consumer_side(ext)
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        assert negotiator.handle_notification(_ready_notif({LAYERS[0]: 0}))

        def meta(engine_id: str, prefill_request_id: int):
            class _Meta:
                remote = RemoteMeta(
                    block_ids=((),),
                    host="10.0.0.1",
                    port=5555,
                    engine_id=engine_id,
                    request_id="r0",
                    prefill_request_id=prefill_request_id,
                )

            return _Meta()

        worker._demand_fetch_requests = {
            "ra": meta(PRODUCER_ENGINE, 11),
            "rb": meta(PRODUCER_ENGINE, 12),
            "rc": meta("other-engine", 13),
            "rd": meta(PRODUCER_ENGINE, 0),
        }
        ids = negotiator.resolve_request_ids(("ra", "rb"))
        assert ids is not None
        assert ids.tolist() == [11, 12]
        assert ids.dtype == torch.int64 and ids.is_cuda
        # Identical batches reuse the cached device tensor instead of paying
        # another host-to-device upload per layer.
        assert negotiator.resolve_request_ids(("ra", "rb")) is ids
        # A missing ordinal, an unknown request, another producer, and a handoff
        # that never carried an id are all fallbacks rather than errors.
        assert negotiator.resolve_request_ids(("ra", None)) is None
        assert negotiator.resolve_request_ids(("ra", "missing")) is None
        assert negotiator.resolve_request_ids(("ra", "rc")) is None
        assert negotiator.resolve_request_ids(("ra", "rd")) is None
        assert negotiator.resolve_request_ids(()) is None
        # A different batch resolves to a fresh tensor with its own contents.
        ids_b = negotiator.resolve_request_ids(("rb",))
        assert ids_b is not None and ids_b is not ids
        assert ids_b.tolist() == [12]
    finally:
        negotiator.shutdown()


@pytest.mark.parametrize("state", ["before_ready", "after_reject"])
def test_provider_uses_the_nixl_path_until_ready_and_after_reject(ext, state):
    """§14: the fast path exists only between READY and a refusal.

    The decision is taken before anything is published, so both cases must reach
    the host-mediated backend and carry the ordinary ticket, not a peer-fetch
    one, with the shared request slot left untouched.
    """
    negotiator, _worker, _nixl, session, _staging = _consumer_side(ext)
    device = torch.device("cuda:0")
    try:
        negotiator.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        if state == "after_reject":
            # A genuine refusal arrives before READY; one arriving after would
            # be out of order and is ignored instead of retiring the session.
            assert negotiator.handle_notification(
                _reject_notif("producer has no packed regions")
            )
            assert session.rejected is not None
        assert not session.ready

        provider, backend = _provider(session, device=device)
        prepared = _submit_one_step(provider, device)
        try:
            assert not isinstance(prepared.ticket, _PeerFetchStagingTicket)
            assert len(backend.pages) == 2
            assert prepared.remote_lens.cpu().tolist() == [1, 1]
            assert session.read_control() == (0, 0, 0, 0)
        finally:
            provider.abort(prepared)
    finally:
        negotiator.shutdown()


# ---------------------------------------------------------------------------
# The accepted pairing, with a real MPS-hosted copy engine
# ---------------------------------------------------------------------------


class _Pairing:
    """One accepted pairing: consumer session plus MPS-hosted copy engine."""

    def __init__(self, ext, device: int = 0) -> None:
        self.ext = ext
        self.device = device
        (
            self.consumer,
            self.consumer_worker,
            self.consumer_nixl,
            self.session,
            self.staging,
        ) = _consumer_side(ext, device)
        (
            self.producer,
            self.producer_worker,
            self.producer_nixl,
            self.pool_ptr,
            self.pool,
        ) = _producer_side(ext, device)
        _pair(self.consumer_nixl, self.consumer, self.producer_nixl, self.producer)
        self.consumer.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        reply = _wait_for_reply(self.producer_nixl)[1]
        assert reply.startswith(UKV_GPU_READY), (
            f"producer refused the pairing: {reply!r}"
        )
        self.ready = msgspec.msgpack.decode(reply[len(UKV_GPU_READY) :])
        assert self.session.ready
        self.host = self.producer._hosts[CONSUMER_ENGINE]
        # Physical rows are neither contiguous nor ordered, so a lookup that
        # ignored the request's own page directory would resolve another frame.
        self.block_rows = [
            (page * 37 + 5) % NUM_BLOCKS for page in range(NUM_LOGICAL_PAGES)
        ]
        assert len(set(self.block_rows)) == NUM_LOGICAL_PAGES
        self.host.install_request(PREFILL_REQUEST_ID, [self.block_rows])
        self.layer_indices = tuple(self.session.layer_index(name) for name in LAYERS)
        self.last_plan: tuple[torch.Tensor, ...] | None = None

    def close(self) -> None:
        try:
            self.producer.shutdown()
            self.consumer.shutdown()
        finally:
            self.ext.free_device(self.pool_ptr)

    # -- one fetch through the negotiated session --------------------------

    def arm_staging(self) -> None:
        """Poison staging so any byte the engine fails to write is visible."""
        self.staging.fill_(CANARY)
        torch.accelerator.synchronize()

    def plan_tensors(self, pages: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Device-resident decode inputs for one plan, built once and reused."""
        device = self.staging.device
        rows = max(len(pages), 1)
        topk = torch.full((rows, 1), -1, dtype=torch.int32)
        is_remote = torch.zeros((rows, 1), dtype=torch.bool)
        for row, page in enumerate(pages):
            topk[row, 0] = page * BLOCK + (page % BLOCK)
            is_remote[row, 0] = True
        return {
            "topk_indices": topk.to(device),
            "is_remote": is_remote.to(device),
            "is_valid": torch.ones(rows, dtype=torch.bool, device=device),
            "token_to_request": torch.zeros(rows, dtype=torch.int32, device=device),
            "prefill_request_ids": torch.tensor(
                [PREFILL_REQUEST_ID], dtype=torch.int64, device=device
            ),
        }

    def fetch(self, plan: dict[str, torch.Tensor], *, layer: int) -> int:
        """Run the §13 ordering for one plan and return its sequence number."""
        session = self.session
        # No host-issued slot wait: the publish kernel's thread-0 spin gates
        # the payload write.
        offsets, page_ids, total, fetch_seq = session.publish(
            num_requests=1,
            layer_index=self.layer_indices[layer],
            prefill_request_ids=plan["prefill_request_ids"],
            topk_indices=plan["topk_indices"],
            is_remote=plan["is_remote"],
            is_valid=plan["is_valid"],
            token_to_request=plan["token_to_request"],
        )
        indices, counts = session.map_staging_token_indices(
            topk_indices=plan["topk_indices"],
            is_remote=plan["is_remote"],
            is_valid=plan["is_valid"],
            token_to_request=plan["token_to_request"],
            request_page_offsets=offsets,
            logical_page_ids=page_ids,
        )
        session.enqueue_completion_wait(fetch_seq)
        session.wait_fetch_done()
        self.last_plan = (offsets, page_ids, total, indices, counts)
        return fetch_seq

    def check_staging(self, pages: tuple[int, ...], *, layer: int) -> None:
        """Every staging slot equals the frame the producer table resolves."""
        compact = sorted(set(pages))
        staging = self.staging.view(-1).cpu()
        offset = LAYER_OFFSETS[layer]
        for slot, page in enumerate(compact):
            source = self.block_rows[page] * FRAME_STRIDE_BYTES + offset
            expect = self.pool[source : source + PAYLOAD_BYTES]
            begin = slot * FRAME_STRIDE_BYTES
            actual = staging[begin : begin + PAYLOAD_BYTES]
            assert torch.equal(expect, actual), (
                f"slot {slot} (page {page}, block {self.block_rows[page]}, "
                f"layer {layer}) differs first at byte "
                f"{int((expect != actual).nonzero()[0])}"
            )
            padding = staging[begin + PAYLOAD_BYTES : begin + FRAME_STRIDE_BYTES]
            assert torch.all(padding == CANARY), f"slot {slot} padding was written"
        tail = staging[len(compact) * FRAME_STRIDE_BYTES :]
        assert torch.all(tail == CANARY), "pages past the plan were written"


@requires_mps
def test_duplicate_register_reanswers_ready_and_replays_shadow_table(ext):
    """A duplicate REGISTER gets READY again, and pre-build installs survive.

    The consumer resends until it processes READY, so the answer to a
    duplicate must be the same READY rather than a refusal that could race
    it. And because the scheduler drains page-table installs exactly once,
    rows flushed before the host exists must be replayed from the shadow
    table when the build completes, or the engine faults
    UKV_FAULT_UNKNOWN_REQUEST_ID on the first fetch naming them.
    """
    consumer, _cw, consumer_nixl, session, _staging = _consumer_side(ext)
    producer, _pw, producer_nixl, pool_ptr, _pattern = _producer_side(ext)
    _pair(consumer_nixl, consumer, producer_nixl, producer)
    try:
        rows = [[(page * 37 + 5) % NUM_BLOCKS for page in range(4)]]
        producer.apply_page_table_updates({PREFILL_REQUEST_ID: rows}, ())
        assert not producer._hosts

        consumer.request_registration(PRODUCER_ENGINE, "10.0.0.1", 5555, 1)
        agent, reply = _wait_for_reply(producer_nixl)
        assert agent == CONSUMER_AGENT
        assert reply.startswith(UKV_GPU_READY)
        assert session.ready
        host = producer._hosts[CONSUMER_ENGINE]
        assert host.installed_request_ids() == frozenset({PREFILL_REQUEST_ID})

        # The duplicate is answered with the same READY, not a refusal.
        register_notif = consumer_nixl.sent[0][1]
        assert register_notif.startswith(UKV_GPU_REGISTER)
        sent_before = len(producer_nixl.sent)
        assert producer.handle_notification(register_notif)
        assert len(producer_nixl.sent) == sent_before + 1
        agent, reply = producer_nixl.sent[-1]
        assert agent == CONSUMER_AGENT
        assert reply.startswith(UKV_GPU_READY)
    finally:
        producer.shutdown()
        consumer.shutdown()
        ext.free_device(pool_ptr)


@requires_mps
def test_negotiated_engine_transfers_pages_and_honours_layer_ordinals(ext):
    """§9/§16: REGISTER→READY, then real page transfer over the accepted pairing.

    The same pages are fetched for two layers. Nothing else pins the negotiated
    layer ordinal down: the consumer never learns a byte offset, so if the
    ordinal were ignored both layers would produce identical staging.
    """
    pairing = _Pairing(ext)
    try:
        assert pairing.ready["producer_engine_id"] == PRODUCER_ENGINE
        assert pairing.ready["persistent_ctas"] == 4
        assert pairing.ready["layer_index_by_name"] == {LAYERS[0]: 0, LAYERS[1]: 1}
        capabilities = pairing.ready["capabilities"]
        assert capabilities["abi_version"] == UKV_PEER_FETCH_ABI_VERSION
        assert capabilities["peer_access"] is True
        assert pairing.host.installed_request_ids() == frozenset({PREFILL_REQUEST_ID})

        plan = pairing.plan_tensors(PLAN_PAGES)
        snapshots = []
        for layer in range(len(LAYERS)):
            pairing.arm_staging()
            fetch_seq = pairing.fetch(plan, layer=layer)
            torch.accelerator.synchronize()
            assert pairing.session.read_control() == (0, fetch_seq, 0, 0)
            pairing.check_staging(PLAN_PAGES, layer=layer)
            offsets, page_ids, total, indices, counts = pairing.last_plan
            assert int(total.item()) == len(PLAN_PAGES)
            assert offsets.cpu().tolist() == [0, len(PLAN_PAGES)]
            assert page_ids[: len(PLAN_PAGES)].cpu().tolist() == list(PLAN_PAGES)
            assert counts.cpu().tolist() == [1] * len(PLAN_PAGES)
            assert indices[:, 0].cpu().tolist() == [
                slot * BLOCK + (page % BLOCK) for slot, page in enumerate(PLAN_PAGES)
            ]
            snapshots.append(pairing.staging.view(-1).cpu())
        assert not torch.equal(snapshots[0], snapshots[1])
    finally:
        pairing.close()


@requires_mps
def test_zero_miss_fetch_completes_without_writing_staging(ext):
    """A well-formed empty plan is a normal step, not a special case.

    Every layer of every decode step publishes, whether or not anything missed,
    so an empty page list must still hand the slot back and publish completion;
    otherwise the next layer's slot wait would never be satisfied.
    """
    pairing = _Pairing(ext)
    try:
        empty = pairing.plan_tensors(())
        plan = pairing.plan_tensors(PLAN_PAGES)
        pairing.arm_staging()
        for step in range(3):
            fetch_seq = pairing.fetch(empty, layer=0)
            torch.accelerator.synchronize()
            assert pairing.session.read_control() == (0, fetch_seq, 0, 0)
            offsets, _page_ids, total, indices, counts = pairing.last_plan
            assert int(total.item()) == 0
            assert offsets.cpu().tolist() == [0, 0]
            assert counts.cpu().tolist() == [0]
            assert torch.all(indices < 0)
            assert torch.all(pairing.staging == CANARY), f"step {step} wrote staging"

        # The engine is still serving: a non-empty plan right after the empty
        # ones must transfer normally.
        fetch_seq = pairing.fetch(plan, layer=0)
        torch.accelerator.synchronize()
        assert pairing.session.read_control() == (0, fetch_seq, 0, 0)
        pairing.check_staging(PLAN_PAGES, layer=0)
    finally:
        pairing.close()


@requires_mps
def test_ten_thousand_serial_fetches_reuse_the_single_slot(ext):
    """§5/§13: one shared slot serves an unbounded number of sequential steps.

    A single-slot SPSC protocol has no queue, so every step depends on the
    previous one having released the slot and published its own completion
    sequence. A missed release or a sequence number that fails to advance
    monotonically shows up as a hang rather than as wrong bytes, which is why
    the count has to be large and the plan has to rotate: each iteration must
    depend on the previous iteration's staging having been overwritten.
    """
    pairing = _Pairing(ext)
    try:
        plans = [
            pairing.plan_tensors(tuple(page + shift for page in PLAN_PAGES))
            for shift in range(NUM_LOGICAL_PAGES - max(PLAN_PAGES))
        ]
        pairing.arm_staging()
        started = time.monotonic()
        for step in range(SERIAL_FETCHES):
            shift = step % len(plans)
            layer = step % len(LAYERS)
            fetch_seq = pairing.fetch(plans[shift], layer=layer)
            assert fetch_seq == step + 1
            if (step + 1) % SERIAL_CHECK_EVERY == 0:
                torch.accelerator.synchronize()
                assert pairing.session.read_control() == (0, fetch_seq, 0, 0)
                pairing.check_staging(
                    tuple(page + shift for page in PLAN_PAGES), layer=layer
                )
                pairing.arm_staging()
        torch.accelerator.synchronize()
        ready, completion_seq, fault_code, fault_detail = pairing.session.read_control()
        assert (ready, fault_code, fault_detail) == (0, 0, 0)
        assert completion_seq == SERIAL_FETCHES
        elapsed = time.monotonic() - started
        assert elapsed < SERIAL_BUDGET_S, (
            f"{SERIAL_FETCHES} serial fetches took {elapsed:.1f}s"
        )
    finally:
        pairing.close()


@requires_mps
def test_mps_child_death_terminates_service(ext):
    """§9 step 9: after READY a dead engine is fatal, never a downgrade.

    The kill happens in a subprocess because the engine's CTAs are resident and
    still mapped onto this process's staging: tearing that down under the kernel
    is precisely the uncontained failure whose containment is being asserted, so
    it must not be allowed to poison the rest of the session.
    """
    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "child-death"],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert CHILD_DEATH_SENTINEL in result.stdout, result.stdout + result.stderr


def _run_child_death_case() -> int:
    """Kill the MPS client after READY and require a terminal error."""
    ext = _extension()
    torch.accelerator.set_device_index(0)
    pairing = _Pairing(ext)
    process = pairing.host._process
    assert process is not None and process.is_alive()
    pairing.host.check_alive()
    process.kill()
    process.join(60)
    assert not process.is_alive()

    try:
        pairing.producer.check_alive()
    except RuntimeError as error:
        message = str(error)
    else:
        print("engine death was not reported")
        return 1
    assert "died" in message and CONSUMER_ENGINE in message, message

    # A table update after the engine is gone must fail the same way rather than
    # silently accept work no engine will ever do.
    try:
        pairing.producer.apply_page_table_updates({PREFILL_REQUEST_ID: [[0]]}, ())
    except (RuntimeError, EOFError, BrokenPipeError, OSError):
        pass
    else:
        print("a page table update was accepted by a dead engine")
        return 1

    print(CHILD_DEATH_SENTINEL)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["child-death"]:
        raise SystemExit(f"unknown mode {sys.argv[1:]}")
    status = _run_child_death_case()
    sys.stdout.flush()
    sys.stderr.flush()
    # The dead client's CTAs were writing this process's staging through an IPC
    # mapping, so ordinary CUDA teardown here is not meaningful.
    os._exit(status)
