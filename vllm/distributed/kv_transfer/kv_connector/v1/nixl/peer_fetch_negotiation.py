# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""§9 negotiation for the compact miss-page peer fetch.

Two processes can only share device memory after they have agreed on three
things: that they are on the same machine and kernel boot, that they are talking
about the same physical devices, and that the shared structures have identical
layouts. None of those can be assumed — ordinals are per-process, handles are
per-boot, and a mismatched build produces silent corruption rather than an
error — so a negotiation must precede any handle exchange.

The negotiation is deliberately asymmetric. The requesting side can describe
only itself: whether the copy engine can actually run is a property of the other
machine's devices, driver and runtime environment, so every capability gate is
evaluated where the engine will run. Its answer is one of two terminal states:
accepted, after which the fast path exists and any subsequent failure is fatal
because published work cannot be recalled; or refused, which is not an error at
all but the decision to keep using the ordinary host-mediated transfer.

Refusals are therefore cached per peer. Re-asking every step would spend a round
trip to learn something that cannot change while both processes live.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    page_sha256,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _PAGE_HASH_ALL,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_FAULT,
    UKV_GPU_OWNER_BIND,
    UKV_GPU_OWNER_BOUND,
    UKV_GPU_OWNER_REJECT,
    UKV_GPU_READY,
    UKV_GPU_REGISTER,
    UKV_GPU_REJECT,
    UKV_WARM_ACK,
    UKV_WARM_DONE,
    UKV_WARM_REJECT,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.unified_kv.export_gate import (
    get_handoff_export_gate,
    peek_handoff_export_gate,
)
from vllm.v1.unified_kv.peer_fetch import (
    PeerFetchGeometry,
    PeerFetchPackedLayout,
    PeerFetchProducerHost,
    PeerFetchRejected,
    PeerFetchSession,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.v1.unified_kv.staging import StagingPageGeometry

logger = init_logger(__name__)

_PAGE_HASH = os.environ.get("UNIFIED_KV_PAGE_HASH") == "1"
# UNIFIED_KV_OWNER_TRACE=1 logs page-table installs and every owner-binding
# decision, each (request, outcome) once.
_OWNER_TRACE = os.environ.get("UNIFIED_KV_OWNER_TRACE") == "1"
_owner_traced: set[tuple[int, str]] = set()


def _trace_owner(prefill_request_id: int, outcome: str, detail: str = "") -> None:
    key = (int(prefill_request_id), outcome)
    if key in _owner_traced:
        return
    _owner_traced.add(key)
    logger.info(
        "UKV owner trace: request=%d %s %s", prefill_request_id, outcome, detail
    )


# How long a consumer waits for READY/REJECT before resending UKV_GPU_REGISTER.
# The producer's answer can take seconds (handshake-back plus copy-engine
# build), so per-step resends only spam the control plane; a duplicate that
# does arrive is answered idempotently (see _handle_register).
_REGISTRATION_RETRY_INTERVAL_S = 1.0


def _encode(prefix: bytes, payload: dict[str, Any]) -> bytes:
    return prefix + msgspec.msgpack.encode(payload)


def _decode(prefix: bytes, notif: bytes) -> dict[str, Any]:
    payload = msgspec.msgpack.decode(notif[len(prefix) :])
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping payload, got {type(payload).__name__}")
    return payload


def _consumer_stage(payload: Mapping[str, Any]) -> tuple[int, int]:
    """(pp_rank, pp_size) of the consumer worker; single-stage if absent."""
    return (
        int(payload.get("consumer_pp_rank", 0)),
        int(payload.get("consumer_pp_size", 1)),
    )


def _consumer_worker_rank(payload: Mapping[str, Any], tp_size: int) -> int:
    """The consumer worker's rank among all of its engine's (pp, tp) workers.

    Owner bindings key on it, so the same TP rank of two pipeline stages is
    two owners; without pipeline parallelism it is the TP rank.
    """
    pp_rank, _ = _consumer_stage(payload)
    return pp_rank * tp_size + int(payload.get("consumer_tp_rank", -1))


class PeerFetchNegotiator:
    """Drives §9 on both sides of one NIXL worker.

    A worker can be a consumer of one peer and a producer for another, so both
    roles live here; which one runs is decided by which notification arrives.
    """

    def __init__(self, worker: NixlBaseConnectorWorker) -> None:
        self._worker = worker
        # Consumer state: one session per producer engine, plus the peers that
        # have already refused, so a refusal costs one round trip per peer and
        # not one per step.
        self._session: PeerFetchSession | None = None
        self._session_engine_id: str | None = None
        # engine_id -> monotonic time of the last REGISTER sent; a resend is
        # due once the entry is older than the retry interval.
        self._pending_registration: dict[str, float] = {}
        self._refused: dict[str, str] = {}
        # Producer state: one hosted engine per consumer engine.
        self._hosts: dict[str, PeerFetchProducerHost] = {}
        # Consumer engines whose copy engine is being built on a background
        # thread; duplicates arriving during the build are ignored because the
        # READY re-answer below covers a lost reply.
        self._building: set[str] = set()
        # The READY payload per hosted consumer, kept so a duplicate
        # UKV_GPU_REGISTER can be re-answered instead of refused.
        self._ready_payloads: dict[str, dict[str, Any]] = {}
        # Shadow of the producer request table. Installs are drained from the
        # scheduler exactly once, so a host that does not exist yet (or is not
        # ready) would silently lose rows and the engine would later fault
        # UKV_FAULT_UNKNOWN_REQUEST_ID; the shadow is replayed into every host
        # when its build completes. Guards _hosts/_ready_payloads too.
        self._page_table: dict[int, Any] = {}
        # UNIFIED_KV_PAGE_HASH: install-time page hashes of installed requests.
        self._page_hash_history: dict[int, dict[tuple[int, int], str]] = {}
        # A request id is mutable in exactly one consumer host. Installs can
        # arrive before this binding exists; they remain in the shadow table
        # until the owner session is READY and has claimed the request.
        self._request_owners: dict[int, tuple[str, int, int]] = {}
        self._request_generations: dict[int, int] = {}
        self._owner_bind_sent: set[int] = set()
        self._owner_bound: set[int] = set()
        self._warm_done_seen: set[tuple[str, int, int, int]] = set()
        from vllm.v1.unified_kv.config import get_unified_kv_config

        self._conserve_pool = get_unified_kv_config().conserve_pool
        # resolve_request_ids cache: the device tensor depends only on the
        # int ids, so identical batches across the step's layers reuse it
        # instead of paying a synchronous pageable H2D copy per layer.
        self._resolved_ids_cache: dict[tuple[int, ...], torch.Tensor] = {}
        # Ring of pinned staging buffers for async H2D uploads; rotating
        # avoids rewriting a buffer a still-queued copy may be reading.
        self._resolved_ids_pinned: list[torch.Tensor] | None = None
        self._resolved_ids_ring_idx = 0
        self._hosts_lock = threading.Lock()

    # --- consumer role -------------------------------------------------- #

    @property
    def session(self) -> PeerFetchSession | None:
        return self._session

    def attach_session(self, session: PeerFetchSession) -> None:
        """Adopt the consumer session created when staging was registered."""
        self._session = session

    def create_session(
        self,
        staging_buffer: torch.Tensor,
        layer_geometries: Mapping[str, StagingPageGeometry],
        *,
        namespace_id: int,
    ) -> PeerFetchSession | None:
        """Build the consumer session over the already-allocated staging pool.

        The engine copies one page-sized extent per page, so all participating
        layers must agree on the payload and destination slot size; a
        disagreement is a configuration this path cannot serve, not a per-step
        fallback.
        """
        if self._session is not None:
            return self._session
        if not layer_geometries:
            return None
        from vllm.v1.unified_kv.config import get_unified_kv_config

        target_page = get_unified_kv_config().csa_storage_page_size
        # The staging arena may mix the partial-residency split-attention layers
        # (page16) with full-attention caches that keep the default storage page.
        # The single-slot FetchRequest copies one payload size, so only the
        # layers matching the configured CSA storage page join the fast path;
        # the rest keep the host-mediated path. When every layer already matches
        # (uniform page), the filter is a no-op.
        geometries = [
            g for g in layer_geometries.values() if g.storage_block_size == target_page
        ] or list(layer_geometries.values())
        first = geometries[0]
        for other in geometries[1:]:
            if (
                other.payload_bytes != first.payload_bytes
                or other.destination_slot_bytes != first.destination_slot_bytes
                or other.storage_block_size != first.storage_block_size
            ):
                logger.info(
                    "Unified KV peer fetch disabled: layers disagree on page "
                    "geometry, so one compact request cannot describe them all."
                )
                return None
        device = staging_buffer.device.index
        if device is None:
            return None

        try:
            # Size the producer's per-request row chunk from the model's real
            # page count, not the kernel's hard upper bound: the row arena's
            # chunk count is the conservation concurrency ceiling, and the
            # 8192-page default wastes it ~32x for a 16k-token model.
            max_pages = None
            try:
                spec = self._worker.kv_cache_config.kv_cache_groups[
                    namespace_id
                ].kv_cache_spec
                max_model_len = int(self._worker.vllm_config.model_config.max_model_len)
                max_pages = -(-max_model_len // int(spec.block_size))
            except Exception:
                max_pages = None
            session = PeerFetchSession(
                device=device,
                staging_buffer=staging_buffer,
                geometry=PeerFetchGeometry(
                    storage_block_size=int(first.storage_block_size),
                    payload_bytes=int(first.payload_bytes),
                    destination_slot_bytes=int(first.destination_slot_bytes),
                ),
                namespace_id=int(namespace_id),
                use_tma=get_unified_kv_config().peer_fetch_use_tma,
                max_pages_per_request=max_pages,
            )
        except Exception:
            logger.warning(
                "Unified KV peer fetch session could not be created; the "
                "host-mediated path stays in use.",
                exc_info=True,
            )
            return None
        self._session = session
        return session

    def resolve_request_ids(self, request_ids: Sequence[str | None]):
        """Map this step's request ordinals to producer request ids.

        Returns None when the batch cannot be described by one compact request:
        an unknown request, a missing id, or requests belonging to different
        producer ranks. That last case matters because the copy engine resolves
        pages against exactly one producer's page table.
        """
        session = self._session
        if session is None or not session.ready:
            return None
        engine_id = self._session_engine_id
        requests = getattr(self._worker, "_demand_fetch_requests", {})
        ids: list[int] = []
        for request_id in request_ids:
            if request_id is None:
                return None
            meta = requests.get(request_id)
            if meta is None or meta.remote is None:
                return None
            if meta.remote.engine_id != engine_id:
                return None
            prefill_request_id = int(meta.remote.prefill_request_id)
            if prefill_request_id <= 0:
                return None
            ids.append(prefill_request_id)
        if not ids:
            return None
        if self._conserve_pool and not self._ensure_owner_bindings(ids):
            return None
        key = tuple(ids)
        cached = self._resolved_ids_cache.get(key)
        if cached is not None:
            return cached
        # Stage through pinned memory and copy asynchronously: a direct
        # torch.tensor(..., device=cuda) is a synchronous pageable H2D copy
        # that stream-orders after the layer's queued kernels and blocks the
        # host until the GPU drains them. The ids are pure host data, so the
        # only ordering requirement is that the consumer kernel (queued later
        # on this stream) reads after the copy, which the stream guarantees.
        device = session.staging_device
        if len(ids) <= 64:
            if self._resolved_ids_pinned is None:
                self._resolved_ids_pinned = [
                    torch.empty(64, dtype=torch.int64, pin_memory=True)
                    for _ in range(4)
                ]
            ring = self._resolved_ids_pinned
            buf = ring[self._resolved_ids_ring_idx % len(ring)]
            self._resolved_ids_ring_idx += 1
            pinned = buf[: len(ids)]
            pinned.copy_(torch.as_tensor(ids, dtype=torch.int64))
            result = torch.empty(len(ids), dtype=torch.int64, device=device)
            result.copy_(pinned, non_blocking=True)
        else:
            result = torch.tensor(ids, dtype=torch.int64, device=device)
        if len(self._resolved_ids_cache) >= 32:
            self._resolved_ids_cache.clear()
        self._resolved_ids_cache[key] = result
        return result

    def _ensure_owner_bindings(self, prefill_request_ids: Sequence[int]) -> bool:
        """Bind requests to this consumer before publishing any fetch."""
        if not self._conserve_pool:
            return True
        session = self._session
        engine_id = self._session_engine_id
        if session is None or not session.ready or engine_id is None:
            return False
        requests = self._worker._demand_fetch_requests
        to_bind: list[tuple[int, int]] = []
        for request_id in prefill_request_ids:
            if request_id in self._owner_bound:
                continue
            meta = next(
                (
                    candidate
                    for candidate in requests.values()
                    if candidate.remote is not None
                    and candidate.remote.prefill_request_id == request_id
                ),
                None,
            )
            if meta is None or meta.remote is None:
                continue
            to_bind.append((request_id, int(meta.remote.request_generation)))
        if not to_bind:
            return all(
                request_id in self._owner_bound for request_id in prefill_request_ids
            )
        agents = self._worker._remote_agents.get(engine_id) or {}
        agent_name = agents.get(self._worker.tp_rank)
        if agent_name is None:
            raise RuntimeError(
                f"producer {engine_id!r} has no rank {self._worker.tp_rank} agent"
            )
        payload = {
            "consumer_engine_id": self._worker.engine_id,
            "consumer_tp_rank": self._worker.tp_rank,
            "consumer_tp_size": self._worker.world_size,
            **self._stage_fields(),
            "bindings": [
                {
                    "prefill_request_id": request_id,
                    "request_generation": generation,
                }
                for request_id, generation in to_bind
            ],
        }
        if _OWNER_TRACE:
            for request_id, generation in to_bind:
                _trace_owner(
                    request_id, "bind_sent", f"gen={generation} to={engine_id}"
                )
        self._send(agent_name, UKV_GPU_OWNER_BIND, payload)
        self._owner_bind_sent.update(request_id for request_id, _ in to_bind)
        return False

    def _stage_fields(self) -> dict[str, int]:
        """This consumer worker's pipeline stage, for multi-stage engines only.

        A single-stage engine sends no stage fields, which a producer reads
        as stage 0 of 1.
        """
        stage = self._worker_stage()
        if stage[1] == 1:
            return {}
        return {"consumer_pp_rank": stage[0], "consumer_pp_size": stage[1]}

    def _worker_stage(self) -> tuple[int, int]:
        worker = self._worker
        return getattr(worker, "pp_rank", 0), getattr(worker, "pp_size", 1)

    def _stage_mismatch(self, payload: Mapping[str, Any]) -> str | None:
        """Why a consumer worker of another pipeline stage cannot pair here."""
        consumer, producer = _consumer_stage(payload), self._worker_stage()
        if consumer != producer:
            return (
                f"consumer pipeline stage {consumer[0]} of {consumer[1]} does not "
                f"match producer stage {producer[0]} of {producer[1]}"
            )
        return None

    def resolve_request_id_host(self, request_id: str) -> int | None:
        """Host-side producer id for one consumer request, or None.

        The fetch path resolves a whole batch into a device tensor; per-remap
        writeback bookkeeping must not pay a GPU sync for the same fact.
        """
        session = self._session
        if session is None or not session.ready:
            return None
        requests = getattr(self._worker, "_demand_fetch_requests", {})
        meta = requests.get(request_id)
        if meta is None or meta.remote is None:
            return None
        if meta.remote.engine_id != self._session_engine_id:
            return None
        prefill_request_id = int(meta.remote.prefill_request_id)
        return prefill_request_id if prefill_request_id > 0 else None

    def ensure_request_ready(self, request_id: str) -> bool:
        """Advance request binding without blocking notification polling."""
        meta = self._worker._demand_fetch_requests.get(request_id)
        if meta is None or meta.remote is None:
            raise RuntimeError(
                f"Unified KV request {request_id!r} has no remote metadata"
            )
        if meta.remote.prefill_request_id <= 0:
            raise RuntimeError(f"Unified KV request {request_id!r} has no producer id")
        session = self._session
        if session is None:
            raise RuntimeError("Unified KV conservation requires a peer-fetch session")
        if session.rejected is not None:
            raise RuntimeError(f"Unified KV peer fetch rejected: {session.rejected}")
        if not session.ready:
            return False
        if meta.remote.engine_id != self._session_engine_id:
            raise RuntimeError(
                f"Unified KV request {request_id!r} belongs to a different producer"
            )
        return self.ensure_owner_binding(int(meta.remote.prefill_request_id))

    def ensure_owner_binding(self, prefill_request_id: int) -> bool:
        """Return whether one request has an acknowledged owner binding."""
        request_id = int(prefill_request_id)
        if request_id in self._owner_bound:
            return True
        return self._ensure_owner_bindings((request_id,))

    def request_registration(self, engine_id: str, host: str, port: int, tp_size: int):
        """Ask ``engine_id`` to host a copy engine for this worker's session.

        Retries until READY or a refusal, but at most once per retry interval:
        the producer's answer can take seconds (it may need a handshake-back
        and a copy-engine build first), and a duplicate REGISTER is answered
        idempotently, so a faster resend cadence buys nothing.
        """
        session = self._session
        if session is None or session.ready:
            return
        if engine_id in self._refused:
            return
        now = time.monotonic()
        last_sent = self._pending_registration.get(engine_id)
        if last_sent is not None and now - last_sent < _REGISTRATION_RETRY_INTERVAL_S:
            return
        if self._session_engine_id is not None and self._session_engine_id != engine_id:
            # One session drives one shared request slot, so it can only be
            # paired with one producer; a second peer keeps the NIXL path.
            self._refused[engine_id] = (
                "this consumer session is already paired with engine "
                f"{self._session_engine_id}"
            )
            return

        worker = self._worker
        # The handshake owns the agent names ``send_notif`` needs, so the
        # registration cannot be sent before it completes.
        future = worker._ensure_handshake(engine_id, host, port, tp_size)
        if future is not None:
            return
        agents = worker._remote_agents.get(engine_id)
        if not agents:
            return

        payload = session.registration_payload()
        payload["consumer_engine_id"] = worker.engine_id
        payload["consumer_tp_rank"] = worker.tp_rank
        payload["consumer_tp_size"] = worker.world_size
        payload.update(self._stage_fields())
        # Pull mode only has this side initiate handshakes, so the producer
        # has no other way to learn this engine's address; hand it over so
        # the producer can hand shake back before answering.
        payload["consumer_host"] = worker.side_channel_host
        payload["consumer_port"] = worker.side_channel_port
        notif = _encode(UKV_GPU_REGISTER, payload)
        # Only this rank's counterpart may answer: the engine writes into this
        # rank's staging buffer, so a different rank's pool is the wrong source.
        agent_name = agents.get(worker.tp_rank)
        if agent_name is None:
            self._refused[engine_id] = (
                f"producer has no rank {worker.tp_rank} agent to pair with"
            )
            return
        try:
            worker.nixl_wrapper.send_notif(agent_name, notif_msg=notif)
        except Exception:
            logger.exception(
                "Unified KV peer fetch registration to engine %s failed to send",
                engine_id,
            )
            return
        self._pending_registration[engine_id] = now
        self._session_engine_id = engine_id
        logger.info(
            "Unified KV peer fetch registration sent to engine %s rank %s (%dB)",
            engine_id,
            worker.tp_rank,
            len(notif),
        )

    def _handle_ready(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_READY, notif)
        engine_id = str(payload.get("producer_engine_id", ""))
        self._pending_registration.pop(engine_id, None)
        session = self._session
        if session is None:
            logger.warning(
                "Unified KV peer fetch READY from engine %s has no local session",
                engine_id,
            )
            return
        layer_index_by_name = payload.get("layer_index_by_name") or {}
        if not layer_index_by_name:
            # Without the producer's own layer ordinals the engine's offset array
            # cannot be indexed, so an empty table is a refusal, not readiness.
            session.mark_rejected("producer reported no layer ordinals")
            self._refused[engine_id] = "producer reported no layer ordinals"
            return
        session.mark_ready(
            capabilities=payload.get("capabilities") or {},
            layer_index_by_name=layer_index_by_name,
        )

    def _handle_reject(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_REJECT, notif)
        engine_id = str(payload.get("producer_engine_id", ""))
        reason = str(payload.get("reason", "unspecified"))
        self._pending_registration.pop(engine_id, None)
        # A duplicate REGISTER is re-answered with READY, so a REJECT for an
        # already-READY session can only arrive out of order; it must not
        # downgrade the session back to the host path.
        if self._session is not None and self._session.ready:
            return
        self._refused[engine_id] = reason
        if self._session_engine_id == engine_id:
            self._session_engine_id = None
        if self._session is not None:
            self._session.mark_rejected(reason)

    def _handle_owner_bound(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_BOUND, notif)
        for item in payload.get("bindings") or ():
            request_id = int(item["prefill_request_id"])
            self._owner_bind_sent.add(request_id)
            self._owner_bound.add(request_id)
            if _OWNER_TRACE:
                _trace_owner(request_id, "bound")

    def _handle_owner_reject(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_REJECT, notif)
        reason = str(payload.get("reason", "request owner binding rejected"))
        if self._session is not None and not self._session.ready:
            self._session.mark_rejected(reason)
            return
        from vllm.v1.unified_kv.peer_fetch import latch_connector_fault

        latch_connector_fault(
            "owner_reject", f"Unified KV request owner binding failed: {reason}"
        )

    def send_warm_done(self, payload: dict[str, Any]) -> None:
        """Notify the producer that its static warm pages were consumed."""
        engine_id = str(payload["producer_engine_id"])
        agents = self._worker._remote_agents.get(engine_id) or {}
        agent_name = agents.get(self._worker.tp_rank)
        if agent_name is None:
            raise RuntimeError(
                f"producer {engine_id!r} has no rank {self._worker.tp_rank} agent"
            )
        self._send(agent_name, UKV_WARM_DONE, payload)

    def _handle_warm_ack(self, notif: bytes) -> None:
        payload = _decode(UKV_WARM_ACK, notif)
        on_ack = getattr(self._worker, "on_unified_kv_warm_ack", None)
        if on_ack is not None:
            on_ack(
                prefill_request_id=int(payload.get("prefill_request_id", 0)),
                producer_request_id=str(payload.get("producer_request_id", "")),
                request_generation=int(payload.get("request_generation", -1)),
                handoff_epoch=int(payload.get("handoff_epoch", -1)),
            )

    def _handle_warm_reject(self, notif: bytes) -> None:
        payload = _decode(UKV_WARM_REJECT, notif)
        from vllm.v1.unified_kv.peer_fetch import latch_connector_fault

        latch_connector_fault(
            "warm_reject",
            f"Unified KV warm ownership transfer failed: "
            f"{payload.get('reason', 'unspecified')}",
        )

    def _handle_fault(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_FAULT, notif)
        # §9 step 9: after READY there is no fallback, so a producer-side engine
        # failure cannot be downgraded to a warning. It is latched rather than
        # raised because this runs in get_finished, past this step's fault
        # check; the model runner reports it on the next step.
        from vllm.v1.unified_kv.peer_fetch import latch_connector_fault

        latch_connector_fault(
            "producer_engine_fault",
            f"Unified KV peer fetch engine on producer "
            f"{payload.get('producer_engine_id')} faulted: "
            f"{payload.get('reason')}",
        )

    # --- producer role -------------------------------------------------- #

    def _handle_register(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_REGISTER, notif)
        consumer_engine_id = str(payload.get("consumer_engine_id", ""))
        agent_name = self._consumer_agent(payload)
        if agent_name is None:
            # Pull mode only has the consumer initiate handshakes, so this
            # producer has no reason to have handshaken with it yet. Start
            # one back toward the address the consumer advertised; the
            # consumer resends UKV_GPU_REGISTER, so the next attempt answers
            # once the handshake has populated ``_remote_agents``.
            host = payload.get("consumer_host")
            port = payload.get("consumer_port")
            if host and port:
                self._worker._ensure_handshake(
                    consumer_engine_id,
                    str(host),
                    int(port),
                    int(payload.get("consumer_tp_size", self._worker.world_size)),
                )
            return
        if int(payload.get("consumer_tp_rank", -1)) != self._worker.tp_rank:
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {
                    "producer_engine_id": self._worker.engine_id,
                    "reason": f"consumer rank {payload.get('consumer_tp_rank')} "
                    f"does not match producer rank {self._worker.tp_rank}",
                },
            )
            return
        if (reason := self._stage_mismatch(payload)) is not None:
            # This worker's packed pool holds only its stage's layers.
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {"producer_engine_id": self._worker.engine_id, "reason": reason},
            )
            return
        with self._hosts_lock:
            ready_payload = self._ready_payloads.get(consumer_engine_id)
            if ready_payload is not None:
                # Idempotent re-answer: a duplicate REGISTER means the earlier
                # READY was not processed (or the consumer retried before
                # polling). Resending READY keeps the negotiation convergent;
                # refusing here would race the in-flight READY and could
                # permanently poison the pairing on the consumer.
                self._send(agent_name, UKV_GPU_READY, ready_payload)
                return
            if consumer_engine_id in self._building:
                # Build in flight; the retry after it completes gets the READY.
                return
            self._building.add(consumer_engine_id)
        # The build spawns the copy-engine child and blocks on its ready
        # report for seconds; running it on the worker thread would stall the
        # step pipeline (this handler is called from get_finished).
        threading.Thread(
            target=self._build_host,
            args=(payload, consumer_engine_id, agent_name),
            name=f"ukv-peer-fetch-build-{self._worker.tp_rank}",
            daemon=True,
        ).start()

    def _build_host(
        self, payload: dict[str, Any], consumer_engine_id: str, agent_name: str
    ) -> None:
        """Build the copy engine off the step path, then answer READY/REJECT."""
        try:
            # The capability probe and the IPC export below make CUDA calls,
            # which need this worker's device context in the calling thread.
            current_platform.set_device(self._worker.device_id)
            layout = self.packed_layout()
            host = PeerFetchProducerHost(
                prefill_device=self._worker.device_id,
                consumer_engine_id=consumer_engine_id,
            )
            decode_device, capabilities = host.check_pairing(payload, layout=layout)
            ready = host.start(
                payload,
                decode_device=decode_device,
                layout=layout,
                capabilities=capabilities,
            )
        except PeerFetchRejected as reason:
            logger.info(
                "Unified KV peer fetch registration from %s refused: %s",
                consumer_engine_id,
                reason,
            )
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {
                    "producer_engine_id": self._worker.engine_id,
                    "reason": str(reason),
                },
            )
            return
        except Exception as error:
            # A failure while starting the engine is still recoverable: nothing
            # has been published, so the pairing simply refuses.
            logger.exception(
                "Unified KV peer fetch engine for %s failed to start",
                consumer_engine_id,
            )
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {
                    "producer_engine_id": self._worker.engine_id,
                    "reason": f"engine start failed: {error!r}",
                },
            )
            return
        finally:
            self._building.discard(consumer_engine_id)

        ready_payload = {
            "producer_engine_id": self._worker.engine_id,
            "capabilities": dict(ready.get("capabilities") or {}),
            "layer_index_by_name": dict(layout.layer_index_by_name),
            "persistent_ctas": int(ready.get("persistent_ctas", 0)),
            "use_tma": bool(ready.get("use_tma", False)),
        }
        with self._hosts_lock:
            # Replay every page-table row flushed before this host existed;
            # without the shadow the engine would fault on the first fetch
            # naming such a request (UKV_FAULT_UNKNOWN_REQUEST_ID).
            for prefill_request_id, block_ids in self._page_table.items():
                owner = self._request_owners.get(prefill_request_id)
                if self._conserve_pool and (
                    owner is None or owner[0] != consumer_engine_id
                ):
                    continue
                self._install_rows(
                    host,
                    int(prefill_request_id),
                    block_ids,
                    self._request_generations.get(int(prefill_request_id), 0),
                )
            self._hosts[consumer_engine_id] = host
            self._ready_payloads[consumer_engine_id] = ready_payload
        self._send(agent_name, UKV_GPU_READY, ready_payload)

    def _handle_owner_bind(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_BIND, notif)
        consumer_engine_id = str(payload.get("consumer_engine_id", ""))
        consumer_tp_rank = int(payload.get("consumer_tp_rank", -1))
        consumer_tp_size = int(payload.get("consumer_tp_size", -1))
        consumer_rank = _consumer_worker_rank(payload, consumer_tp_size)
        agent_name = self._consumer_agent(payload)
        if agent_name is None:
            if _OWNER_TRACE:
                for item in payload.get("bindings") or ():
                    _trace_owner(item["prefill_request_id"], "no_consumer_agent")
            return
        export_gate = peek_handoff_export_gate()
        with self._hosts_lock:
            host = self._hosts.get(consumer_engine_id)
            if host is None or not host.ready:
                self._send(
                    agent_name,
                    UKV_GPU_OWNER_REJECT,
                    {
                        "producer_engine_id": self._worker.engine_id,
                        "reason": "consumer owner host is not READY",
                    },
                )
                return
            if consumer_tp_rank != self._worker.tp_rank or (
                consumer_tp_size != self._worker.world_size
            ):
                self._send(
                    agent_name,
                    UKV_GPU_OWNER_REJECT,
                    {
                        "producer_engine_id": self._worker.engine_id,
                        "reason": "consumer TP identity does not match producer",
                    },
                )
                return
            if (reason := self._stage_mismatch(payload)) is not None:
                self._send(
                    agent_name,
                    UKV_GPU_OWNER_REJECT,
                    {"producer_engine_id": self._worker.engine_id, "reason": reason},
                )
                return
            accepted: list[dict[str, int]] = []
            for item in payload.get("bindings") or ():
                request_id = int(item["prefill_request_id"])
                generation = int(item.get("request_generation", 0))
                existing = self._request_owners.get(request_id)
                if existing is not None and existing != (
                    consumer_engine_id,
                    consumer_rank,
                    generation,
                ):
                    self._send(
                        agent_name,
                        UKV_GPU_OWNER_REJECT,
                        {
                            "producer_engine_id": self._worker.engine_id,
                            "reason": (
                                f"request {request_id} is already owned by "
                                f"{existing[0]!r}"
                            ),
                        },
                    )
                    return
                previous_generation = self._request_generations.get(request_id)
                if (
                    previous_generation is not None
                    and previous_generation != generation
                ):
                    self._send(
                        agent_name,
                        UKV_GPU_OWNER_REJECT,
                        {
                            "producer_engine_id": self._worker.engine_id,
                            "reason": f"request {request_id} generation mismatch",
                        },
                    )
                    return
                rows = self._page_table.get(request_id)
                if rows is None and existing is None:
                    # The scheduler's page-table update has not landed yet.
                    # ACKing now would let the consumer publish fetches the
                    # kernel cannot resolve (UKV_FAULT_UNKNOWN_REQUEST_ID
                    # after its retry budget); leaving the id unbound makes
                    # the consumer stay on the host path and retry next step.
                    if _OWNER_TRACE:
                        _trace_owner(request_id, "skip_no_rows")
                    continue
                if export_gate is not None and not export_gate.may_bind(request_id):
                    # A handoff export is still reading this request's pages
                    # on this rank, and the binding is what lets writebacks
                    # rewrite them. The consumer retries next step.
                    if _OWNER_TRACE:
                        _trace_owner(request_id, "skip_export_gate")
                    continue
                if _OWNER_TRACE:
                    _trace_owner(request_id, "accepted", f"gen={generation}")
                self._request_owners[request_id] = (
                    consumer_engine_id,
                    consumer_rank,
                    generation,
                )
                self._request_generations[request_id] = generation
                # A retry must not reset rows changed by warm release/writeback.
                if rows is not None and existing is None:
                    self._install_rows(host, request_id, rows, generation)
                accepted.append(
                    {
                        "prefill_request_id": request_id,
                        "request_generation": generation,
                    }
                )
        self._send(
            agent_name,
            UKV_GPU_OWNER_BOUND,
            {
                "producer_engine_id": self._worker.engine_id,
                "bindings": accepted,
            },
        )

    def _install_rows(
        self,
        host: Any,
        prefill_request_id: int,
        block_ids: Any,
        request_generation: int,
    ) -> int:
        """Install one request's rows, per layer under conservation.

        Per-layer warm releases make the layer namespaces diverge across
        requests, so a conserved install must carry each layer's own row;
        replicating one representative namespace would alias distinct blocks.
        """
        layer_rows = None
        if not self._conserve_pool:
            self._assert_peer_fetch_groups_agree(prefill_request_id, block_ids)
        if _PAGE_HASH:
            self._dump_page_hashes(prefill_request_id, block_ids)
        if self._conserve_pool:
            layout = self.packed_layout()
            groups = self._worker.kv_cache_config.kv_cache_groups
            layer_rows_list: list[list[int] | None] = [None] * len(
                layout.layer_index_by_name
            )
            for group_id, group in enumerate(groups):
                if group_id >= len(block_ids):
                    break
                for layer_name in group.layer_names:
                    ordinal = layout.layer_index_by_name.get(layer_name)
                    if ordinal is None:
                        continue
                    layer_rows_list[ordinal] = [int(row) for row in block_ids[group_id]]
            missing = [
                ordinal for ordinal, rows in enumerate(layer_rows_list) if rows is None
            ]
            if missing:
                raise RuntimeError(
                    f"conserved layer ordinals {missing} have no installed "
                    f"rows for request {prefill_request_id}"
                )
            if len({len(rows) for rows in layer_rows_list if rows is not None}) != 1:
                raise RuntimeError(
                    "conserved layer rows disagree on page count for request "
                    f"{prefill_request_id}"
                )
            layer_rows = [rows for rows in layer_rows_list if rows is not None]
        return host.install_request(
            int(prefill_request_id), block_ids, request_generation, layer_rows
        )

    def _assert_peer_fetch_groups_agree(
        self,
        prefill_request_id: int,
        block_ids: Any,
    ) -> None:
        """Fail closed unless every peer-fetch layer shares one row list.

        Without conservation the producer installs a single representative
        group's rows (``PeerFetchProducerHost.install_request``) and the copy
        engine replays them for every layer at its own ``layer_offsets`` slot.
        That is only correct while the layers allocate in lockstep -- which the
        bundle allocator guarantees, and which per-layer namespace pools happen
        to satisfy because their free lists start identical. Neither is checked
        anywhere else, so a layer that drifts would silently make the consumer
        fetch 20 of 21 layers from the wrong blocks: the KV still decodes, just
        from someone else's pages.
        """
        layout = self.packed_layout()
        groups = self._worker.kv_cache_config.kv_cache_groups
        reference_group: int | None = None
        reference_rows: list[int] | None = None
        for group_id, group in enumerate(groups):
            if group_id >= len(block_ids):
                break
            if not any(
                layer_name in layout.layer_index_by_name
                for layer_name in group.layer_names
            ):
                continue
            rows = [int(row) for row in block_ids[group_id]]
            if reference_rows is None:
                reference_group, reference_rows = group_id, rows
            elif rows != reference_rows:
                raise RuntimeError(
                    "Unified KV peer fetch installs one representative row "
                    f"list, but group {group_id} disagrees with group "
                    f"{reference_group} for request {prefill_request_id}: "
                    f"{len(rows)} vs {len(reference_rows)} rows, first "
                    f"difference at index "
                    f"{next((i for i, (a, b) in enumerate(zip(rows, reference_rows)) if a != b), min(len(rows), len(reference_rows)))}."
                )

    def _dump_page_hashes(self, prefill_request_id: int, block_ids: Any) -> None:
        """Hash the first/last two pages of every group as installed.

        Paired with the consumer-side dump in ``_read_static_warm_blocks`` on
        (group, source block id); a mismatch means the bytes the consumer
        received for that page are not the bytes the producer holds.

        Without pool conservation each install also re-hashes every page of
        the requests still installed: a page whose bytes change while it is
        still installed has been written by someone other than its owner,
        which nothing in the allocator allows. Conservation writebacks do
        rewrite installed pages, so there the check is skipped.
        """
        history = self._page_hash_history
        groups = self._worker.kv_cache_config.kv_cache_groups

        def hash_page(group_id: int, block_id: int) -> str | None:
            if not groups[group_id].layer_names:
                # Another pipeline stage holds this group's layers.
                return None
            layer = sorted(groups[group_id].layer_names)[0]
            tensor = self._worker.device_kv_caches.get(layer)
            if tensor is None or block_id >= tensor.shape[0]:
                return None
            return page_sha256(tensor, block_id)

        for old_req, pages in history.items():
            for (group_id, block_id), old_sha in pages.items():
                current = hash_page(group_id, block_id)
                if current is not None and current != old_sha:
                    logger.warning(
                        "ukvhash-mutated: req=%s group=%d src=%d sha %s -> %s "
                        "while installed (detected at install of req=%s)",
                        old_req,
                        group_id,
                        block_id,
                        old_sha,
                        current,
                        prefill_request_id,
                    )
        pages = {} if self._conserve_pool else history.setdefault(
            prefill_request_id, {}
        )

        for group_id, group in enumerate(groups):
            if group_id >= len(block_ids):
                break
            rows = [int(row) for row in block_ids[group_id]]
            if not rows:
                continue
            indices = (
                range(len(rows))
                if _PAGE_HASH_ALL
                else {0, 1, len(rows) - 2, len(rows) - 1}
            )
            for idx in indices:
                if not 0 <= idx < len(rows):
                    continue
                block_id = rows[idx]
                sha = hash_page(group_id, block_id)
                if sha is None:
                    continue
                pages[(group_id, block_id)] = sha
                logger.info(
                    "ukvhash: req=%s group=%d idx=%d src=%d sha=%s",
                    prefill_request_id,
                    group_id,
                    idx,
                    block_id,
                    sha,
                )

    def _layer_marks(
        self, pages_by_group: dict[int, tuple[int, ...]]
    ) -> tuple[tuple[int, tuple[int, ...]], ...] | str:
        """Map consumer-reported KV groups to conserved layer ordinals.

        Returns one (layer_ordinal, pages) pair per conserved layer, or a
        rejection reason. Consumer group ids index this worker's own
        ``kv_cache_config.kv_cache_groups``; a group whose layers are not in
        the peer-fetch layer set would mark rows in one layer while the
        scheduler frees blocks in another, so it is rejected outright.
        """
        layout = self.packed_layout()
        groups = self._worker.kv_cache_config.kv_cache_groups
        marks: list[tuple[int, tuple[int, ...]]] = []
        for group_id, pages in sorted(pages_by_group.items()):
            if group_id < 0 or group_id >= len(groups):
                return f"warm completion names unknown KV group {group_id}"
            for layer_name in groups[group_id].layer_names:
                ordinal = layout.layer_index_by_name.get(layer_name)
                if ordinal is None:
                    return (
                        f"warm completion group {group_id} layer {layer_name!r} "
                        "is not in the conserved layer set"
                    )
                marks.append((ordinal, pages))
        return tuple(marks)

    def _handle_warm_done(self, notif: bytes) -> None:
        payload = _decode(UKV_WARM_DONE, notif)
        consumer_engine_id = str(payload.get("consumer_engine_id", ""))
        consumer_tp_rank = int(payload.get("consumer_tp_rank", -1))
        expected_tp_size = int(payload.get("expected_tp_size", -1))
        # Every (pp, tp) producer worker must release before the scheduler
        # may free a block; single-stage consumers omit the field.
        expected_world_size = int(payload.get("expected_world_size", expected_tp_size))
        consumer_rank = _consumer_worker_rank(payload, expected_tp_size)
        prefill_request_id = int(payload.get("prefill_request_id", 0))
        generation = int(payload.get("request_generation", -1))
        epoch = int(payload.get("handoff_epoch", -1))
        request_id = str(payload.get("producer_request_id", ""))
        agent_name = self._consumer_agent(payload)
        if agent_name is None:
            return
        identity = (request_id, prefill_request_id, generation, epoch)
        with self._hosts_lock:
            if expected_tp_size != self._worker.world_size:
                self._send(
                    agent_name,
                    UKV_WARM_REJECT,
                    {
                        "producer_engine_id": self._worker.engine_id,
                        "reason": "warm completion TP size mismatch",
                    },
                )
                return
            stage_reason = self._stage_mismatch(payload)
            if stage_reason is None and expected_world_size != (
                self._worker_stage()[1] * self._worker.world_size
            ):
                stage_reason = "warm completion world size mismatch"
            if stage_reason is not None:
                self._send(
                    agent_name,
                    UKV_WARM_REJECT,
                    {
                        "producer_engine_id": self._worker.engine_id,
                        "reason": stage_reason,
                    },
                )
                return
            if self._conserve_pool:
                owner = self._request_owners.get(prefill_request_id)
                if owner is None:
                    rows = self._page_table.get(prefill_request_id)
                    if rows is None:
                        # Benign straggler: the request was retired while this
                        # completion was in flight. There is nothing to release.
                        logger.info(
                            "UKV warm completion for retired request %d "
                            "(generation %d) ignored as a straggler",
                            prefill_request_id,
                            generation,
                        )
                        self._send(
                            agent_name,
                            UKV_WARM_ACK,
                            {
                                "producer_engine_id": self._worker.engine_id,
                                "producer_request_id": request_id,
                                "prefill_request_id": prefill_request_id,
                                "request_generation": generation,
                                "handoff_epoch": epoch,
                            },
                        )
                        return
                    # The ownership notification itself contains the complete
                    # identity, so it can repair a bind retry that raced it.
                    logger.info(
                        "UKV warm completion self-healed the missing owner "
                        "binding for request %d (generation %d)",
                        prefill_request_id,
                        generation,
                    )
                    self._request_owners[prefill_request_id] = (
                        consumer_engine_id,
                        consumer_rank,
                        generation,
                    )
                    self._request_generations[prefill_request_id] = generation
                    host = self._hosts.get(consumer_engine_id)
                    if host is not None and host.ready:
                        self._install_rows(host, prefill_request_id, rows, generation)
                elif owner != (consumer_engine_id, consumer_rank, generation):
                    self._send(
                        agent_name,
                        UKV_WARM_REJECT,
                        {
                            "producer_engine_id": self._worker.engine_id,
                            "reason": "warm completion owner identity mismatch",
                        },
                    )
                    return
            if identity not in self._warm_done_seen:
                pages_by_group = {
                    int(group_id): tuple(sorted(set(int(page) for page in pages)))
                    for group_id, pages in (payload.get("pages_by_group") or {}).items()
                }
                raw_decode_owned = payload.get("decode_owned_pages_by_group")
                legacy_ownership = raw_decode_owned is None
                decode_owned_pages_by_group = {
                    int(group_id): tuple(sorted(set(int(page) for page in pages)))
                    for group_id, pages in (
                        pages_by_group
                        if raw_decode_owned is None
                        else raw_decode_owned
                    ).items()
                }
                if any(
                    group_id not in pages_by_group
                    or not set(pages) <= set(pages_by_group[group_id])
                    for group_id, pages in decode_owned_pages_by_group.items()
                ):
                    self._send(
                        agent_name,
                        UKV_WARM_REJECT,
                        {
                            "producer_engine_id": self._worker.engine_id,
                            "reason": (
                                "decode-owned pages are not a subset of initial "
                                "handoff pages"
                            ),
                        },
                    )
                    return
                if not self._conserve_pool:
                    if legacy_ownership:
                        host = self._hosts.get(consumer_engine_id)
                        if host is None or not host.ready:
                            self._send(
                                agent_name,
                                UKV_WARM_REJECT,
                                {
                                    "producer_engine_id": self._worker.engine_id,
                                    "reason": (
                                        "warm completion owner host is not READY"
                                    ),
                                },
                            )
                            return
                        namespace_id = host._namespace_id
                        if set(decode_owned_pages_by_group) != {namespace_id}:
                            self._send(
                                agent_name,
                                UKV_WARM_REJECT,
                                {
                                    "producer_engine_id": self._worker.engine_id,
                                    "reason": (
                                        "warm completion spans multiple "
                                        "namespaces, but this peer-fetch host "
                                        "owns one namespace"
                                    ),
                                },
                            )
                            return
                        marks = (
                            (
                                -1,
                                decode_owned_pages_by_group.get(namespace_id, ()),
                            ),
                        )
                    else:
                        marks = ()
                else:
                    host = self._hosts.get(consumer_engine_id)
                    if host is None or not host.ready:
                        self._send(
                            agent_name,
                            UKV_WARM_REJECT,
                            {
                                "producer_engine_id": self._worker.engine_id,
                                "reason": "warm completion owner host is not READY",
                            },
                        )
                        return
                    marks_or_reason = self._layer_marks(
                        decode_owned_pages_by_group
                    )
                    if isinstance(marks_or_reason, str):
                        self._send(
                            agent_name,
                            UKV_WARM_REJECT,
                            {
                                "producer_engine_id": self._worker.engine_id,
                                "reason": marks_or_reason,
                            },
                        )
                        return
                    marks = marks_or_reason
                # A short timeout bounds this synchronous pipe command: the
                # child can serialize it behind an in-progress engine build,
                # and expiry must surface as a release failure that leaves
                # ownership with the producer, not as a multi-minute stall of
                # the notification path.
                from vllm.v1.unified_kv.config import get_unified_kv_config

                timeout = get_unified_kv_config().warm_release_timeout_ms / 1000.0
                import os as _os

                if _os.environ.get("UNIFIED_KV_MARK_TRACE"):
                    logger.info(
                        "UKV warm mark: req=%s id=%s marks=%s",
                        request_id,
                        prefill_request_id,
                        [(layer, tuple(pages)) for layer, pages in marks],
                    )
                for layer_index, pages in marks:
                    if pages:
                        host.mark_pages_decode(
                            prefill_request_id,
                            pages,
                            layer_index=layer_index,
                            timeout=timeout,
                        )
                self._warm_done_seen.add(identity)
                record = getattr(self._worker, "record_unified_kv_warm_release", None)
                if record is None:
                    raise RuntimeError(
                        "producer worker cannot record Unified KV warm release"
                    )
                record(
                    request_id=request_id,
                    prefill_request_id=prefill_request_id,
                    request_generation=generation,
                    handoff_epoch=epoch,
                    consumer_engine_id=consumer_engine_id,
                    consumer_tp_rank=consumer_tp_rank,
                    expected_tp_size=expected_tp_size,
                    pages_by_group=pages_by_group,
                    decode_owned_pages_by_group=decode_owned_pages_by_group,
                    expected_world_size=expected_world_size,
                )
        self._send(
            agent_name,
            UKV_WARM_ACK,
            {
                "producer_engine_id": self._worker.engine_id,
                "producer_request_id": request_id,
                "prefill_request_id": prefill_request_id,
                "request_generation": generation,
                "handoff_epoch": epoch,
            },
        )

    def packed_layout(self) -> PeerFetchPackedLayout:
        """Describe this worker's packed KV pool for the copy engine.

        The pool's per-layer byte offsets already exist as transfer metadata, so
        the engine's layer-offset array is derived from them rather than
        recomputed; the ordinals it is indexed by are the same ones the transfer
        descriptors use.
        """
        worker = self._worker
        regions = worker.local_packed_layer_regions
        if not regions:
            raise PeerFetchRejected(
                "producer has no packed per-layer KV regions, so pages have no "
                "single-layer source extent"
            )
        base_addresses = worker.kv_caches_base_addr.get(worker.engine_id, {}).get(
            worker.tp_rank
        )
        if not base_addresses:
            raise PeerFetchRejected("producer has not registered a KV base address")
        from vllm.v1.unified_kv.config import get_unified_kv_config

        target_page = get_unified_kv_config().csa_storage_page_size
        # Mirror the consumer-side geometry filter: only the partial-residency
        # layers (the configured CSA storage page, or their own page when none
        # uses it) join the fast path, so the engine's layer-offset table and
        # ordinal map describe those layers only. Full-attention caches at the
        # default page stay on the host path.
        from vllm.v1.unified_kv.policy import is_sparse_main_spec

        ordered = sorted(regions.values(), key=lambda region: region.region_ordinal)
        ordered = [
            region
            for region in ordered
            if is_sparse_main_spec(self._layer_spec(region.layer_name))
        ]
        ordered = [
            region
            for region in ordered
            if self._storage_block_size(region.layer_name) == target_page
        ] or ordered
        if len({self._storage_block_size(r.layer_name) for r in ordered}) > 1:
            raise PeerFetchRejected(
                "partial-residency layers disagree on storage page size"
            )
        if not ordered:
            raise PeerFetchRejected(
                "no packed layers match the configured CSA storage page"
            )
        frame_stride = ordered[0].frame_stride_bytes
        payload_bytes = ordered[0].payload_bytes
        if any(region.payload_bytes != payload_bytes for region in ordered):
            raise PeerFetchRejected(
                "packed layers disagree on payload size; the engine copies one "
                "extent per page"
            )
        storage_block_size = self._storage_block_size(ordered[0].layer_name)
        from vllm.v1.unified_kv.token_buffer import row_layout_for_spec

        token_layouts = {
            row_layout_for_spec(self._layer_spec(region.layer_name))
            for region in ordered
        }
        token_layout = token_layouts.pop() if len(token_layouts) == 1 else None
        return PeerFetchPackedLayout(
            pointer=int(base_addresses[0]),
            total_bytes=int(frame_stride) * int(ordered[0].num_blocks),
            frame_stride_bytes=int(frame_stride),
            payload_bytes=int(payload_bytes),
            storage_block_size=storage_block_size,
            layer_offsets=tuple(int(region.layer_offset_bytes) for region in ordered),
            layer_index_by_name={
                region.layer_name: index for index, region in enumerate(ordered)
            },
            row_layout=(
                (storage_block_size, *token_layout)
                if token_layout is not None
                else None
            ),
        )

    def _layer_spec(self, layer_name: str):
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

        spec = self._worker._layer_specs.get(layer_name)
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.kv_cache_specs[layer_name]
        return spec

    def _storage_block_size(self, layer_name: str) -> int:
        spec = self._layer_spec(layer_name)
        size = getattr(spec, "storage_block_size", None)
        if not size:
            raise PeerFetchRejected(
                f"producer layer {layer_name!r} has no storage page size"
            )
        return int(size)

    def permute_page_table_rows(
        self, prefill_request_id: int, swaps_by_group: dict[int, tuple[Any, Any]]
    ) -> bool:
        """Follow a C4A permutation in one installed, still unbound request.

        Returns:
            False if the request has no rows or already has an owner, whose
            engine would keep the old rows.
        """
        from vllm.v1.unified_kv.early_install import permute_rows

        prefill_request_id = int(prefill_request_id)
        with self._hosts_lock:
            rows = self._page_table.get(prefill_request_id)
            if rows is None or prefill_request_id in self._request_owners:
                return False
            self._page_table[prefill_request_id] = permute_rows(rows, swaps_by_group)
        return True

    def apply_page_table_updates(
        self,
        installs: dict[int, Any],
        removals: tuple[int, ...],
        export_holds: dict[int, str] | None = None,
        export_hold_cancels: tuple[int, ...] = (),
    ) -> None:
        """Push §5.2 request-table updates into every hosted engine.

        The table is keyed by the producer's own request ids, so one update
        applies to every consumer this worker serves. Updates are also folded
        into the shadow table: installs are drained from the scheduler exactly
        once, so a host built later (or still building) only ever sees them
        via the shadow replay in ``_build_host``. ``export_holds`` (producer
        id -> engine request id) withhold owner bindings until the request's
        handoff export on this rank stopped reading; ``export_hold_cancels``
        drop holds no export will release.
        """
        if not (installs or removals or export_holds or export_hold_cancels):
            return
        if _OWNER_TRACE:
            for prefill_request_id in installs:
                _trace_owner(prefill_request_id, "installed")
            for prefill_request_id in removals:
                _trace_owner(prefill_request_id, "removed")
        # Forget first: a request retired and held again under a new id in
        # one update keeps its engine request id, which keys the gate too.
        forgotten = (*export_hold_cancels, *removals)
        if forgotten and (gate := peek_handoff_export_gate()) is not None:
            for prefill_request_id in forgotten:
                gate.forget(int(prefill_request_id))
        if export_holds:
            gate = get_handoff_export_gate()
            for prefill_request_id, request_id in export_holds.items():
                gate.hold(int(prefill_request_id), request_id)
        with self._hosts_lock:
            for prefill_request_id, block_ids in installs.items():
                self._page_table[int(prefill_request_id)] = block_ids
            for prefill_request_id in removals:
                if self._conserve_pool and int(prefill_request_id) in (
                    self._request_owners
                ):
                    # Retirement while a consumer still owns the binding:
                    # normally the terminal notification retires first, so
                    # this is the dead-peer lease firing with a silent (but
                    # possibly alive) consumer — worth seeing in the logs.
                    logger.warning(
                        "UKV retiring request %d while it still has a live "
                        "consumer owner binding (lease expiry with a silent "
                        "consumer?)",
                        prefill_request_id,
                    )
                self._page_table.pop(int(prefill_request_id), None)
                self._page_hash_history.pop(int(prefill_request_id), None)
                self._request_owners.pop(int(prefill_request_id), None)
                self._request_generations.pop(int(prefill_request_id), None)
                self._owner_bind_sent.discard(int(prefill_request_id))
                self._owner_bound.discard(int(prefill_request_id))
            for host in list(self._hosts.values()):
                if not host.ready:
                    continue
                for prefill_request_id, block_ids in installs.items():
                    owner = self._request_owners.get(int(prefill_request_id))
                    if self._conserve_pool and (
                        owner is None or owner[0] != host.consumer_engine_id
                    ):
                        continue
                    self._install_rows(
                        host,
                        int(prefill_request_id),
                        block_ids,
                        self._request_generations.get(int(prefill_request_id), 0),
                    )
                for prefill_request_id in removals:
                    host.remove_request(int(prefill_request_id))

    def mark_request_pages_decode(
        self,
        prefill_request_id: int,
        logical_page_ids: Sequence[int],
        layer_index: int = -1,
    ) -> int:
        """Mark producer rows decode-owned on the one bound consumer host."""
        if not self._conserve_pool:
            raise RuntimeError("request ownership transfer requires conservation")
        binding = self._request_owners.get(int(prefill_request_id))
        if binding is None:
            raise RuntimeError(
                f"request {prefill_request_id} has no consumer owner binding"
            )
        host = self._hosts.get(binding[0])
        if host is None or not host.ready:
            raise RuntimeError(
                f"owner host {binding[0]!r} is not READY for request "
                f"{prefill_request_id}"
            )
        return host.mark_pages_decode(
            prefill_request_id, logical_page_ids, layer_index=layer_index
        )

    def check_alive(self) -> None:
        for host in list(self._hosts.values()):
            host.check_alive()

    def request_rows(self, prefill_request_id: int) -> dict[str, Any]:
        """Read one installed request's current rows (arrays), by layer name.

        Raises:
            KeyError: If no hosted engine has the request installed.
        """
        with self._hosts_lock:
            hosts = [h for h in self._hosts.values() if h.installs(prefill_request_id)]
        if len(hosts) != 1:
            raise KeyError(
                f"prefill request {prefill_request_id} is installed on "
                f"{len(hosts)} peer-fetch engines"
            )
        rows = hosts[0].request_rows(prefill_request_id)
        layer_index_by_name = self.packed_layout().layer_index_by_name
        if len(rows) != len(layer_index_by_name):
            raise KeyError(
                f"prefill request {prefill_request_id} has {len(rows)} row "
                f"layers, not {len(layer_index_by_name)}"
            )
        return {name: rows[ordinal] for name, ordinal in layer_index_by_name.items()}

    def drain_swapped_block_rings(
        self,
    ) -> tuple[tuple[tuple[int, int], ...], bool]:
        """Drain every hosted engine's producer-APC eviction ring.

        Returns the newly overwritten ``(layer_ordinal, block_id)`` slots and
        whether any engine reported ring overflow (lost entries → caller must
        conservatively clear the producer-side prefix cache).
        """
        from vllm.v1.unified_kv.peer_fetch import decode_swapped_ring_entry

        with self._hosts_lock:
            hosts = list(self._hosts.values())
        slots: list[tuple[int, int]] = []
        overflowed = False
        for host in hosts:
            entries, host_overflowed = host.drain_swapped_block_ring()
            # A slot overwritten again between drains needs one eviction.
            slots.extend(
                decode_swapped_ring_entry(entry) for entry in dict.fromkeys(entries)
            )
            overflowed = overflowed or host_overflowed
        return tuple(slots), overflowed

    # --- routing and teardown ------------------------------------------- #

    def handle_notification(self, notif: bytes) -> bool:
        """Consume one NIXL notification. Returns True if it was ours."""
        if notif.startswith(UKV_GPU_REGISTER):
            self._handle_register(notif)
        elif notif.startswith(UKV_GPU_OWNER_BIND):
            self._handle_owner_bind(notif)
        elif notif.startswith(UKV_GPU_READY):
            self._handle_ready(notif)
        elif notif.startswith(UKV_GPU_OWNER_BOUND):
            self._handle_owner_bound(notif)
        elif notif.startswith(UKV_GPU_REJECT):
            self._handle_reject(notif)
        elif notif.startswith(UKV_GPU_OWNER_REJECT):
            self._handle_owner_reject(notif)
        elif notif.startswith(UKV_WARM_DONE):
            self._handle_warm_done(notif)
        elif notif.startswith(UKV_WARM_ACK):
            self._handle_warm_ack(notif)
        elif notif.startswith(UKV_WARM_REJECT):
            self._handle_warm_reject(notif)
        elif notif.startswith(UKV_GPU_FAULT):
            self._handle_fault(notif)
        else:
            return False
        return True

    def shutdown(self) -> None:
        with self._hosts_lock:
            hosts = list(self._hosts.values())
            self._hosts.clear()
            self._ready_payloads.clear()
            self._page_table.clear()
            self._request_owners.clear()
            self._request_generations.clear()
            self._owner_bind_sent.clear()
            self._owner_bound.clear()
            self._warm_done_seen.clear()
        for host in hosts:
            try:
                host.close()
            except Exception:
                logger.debug("Unified KV peer fetch host close failed", exc_info=True)
        if self._session is not None:
            # The hosts closed above are the engines this process runs *for its
            # consumers*; they are keyed by consumer engine id and say nothing
            # about the producer this session fetches *from*. That producer's
            # copy engine is a child of its own engine process, so its stop can
            # only be proven there. With no such proof available here, the
            # session retains its IPC regions and reports the failure; the
            # owners stay reachable and process teardown reclaims them.
            try:
                self._session.close()
            except Exception:
                logger.exception(
                    "Unified KV peer fetch session retained its IPC regions on "
                    "shutdown: no verified producer stop is available to this "
                    "process. Reclamation is left to process teardown."
                )
            else:
                self._session = None

    def retire_request_owner(self, prefill_request_id: int) -> None:
        """Forget the consumer-side binding after terminal request cleanup."""
        self._owner_bind_sent.discard(int(prefill_request_id))
        self._owner_bound.discard(int(prefill_request_id))

    def serves_consumer(self, engine_id: str) -> bool:
        """Whether this worker hosts a copy engine for consumer ``engine_id``."""
        with self._hosts_lock:
            return engine_id in self._hosts

    def _consumer_agent(self, payload: dict[str, Any]) -> str | None:
        engine_id = str(payload.get("consumer_engine_id", ""))
        agents = self._worker._remote_agents.get(engine_id) or {}
        return agents.get(int(payload.get("consumer_tp_rank", self._worker.tp_rank)))

    def _send(self, agent_name: str, prefix: bytes, payload: dict[str, Any]) -> None:
        try:
            self._worker.nixl_wrapper.send_notif(
                agent_name, notif_msg=_encode(prefix, payload)
            )
        except Exception:
            logger.exception(
                "Unified KV peer fetch failed to send %s to %s",
                prefix.decode().rstrip(":"),
                agent_name,
            )
