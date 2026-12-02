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

import contextlib
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _PAGE_HASH_ALL,
    page_sha256,
    unified_kv_worker_rank,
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
        # Consumer state: up to UKV_MAX_PRODUCERS (4) peer-fetch sessions,
        # one per co-located producer engine, sharing the same staging buffer.
        # Slot 0 is always self._session (primary session) for backward compat.
        self._session: PeerFetchSession | None = None
        self._session_engine_id: str | None = None
        self._sessions_by_engine: dict[str, tuple[int, PeerFetchSession]] = {}
        self._sessions_by_slot: list[PeerFetchSession | None] = [None] * 4
        self._session_template: dict[str, Any] | None = None
        # engine_id -> monotonic time of the last REGISTER sent; a resend is
        # due once the entry is older than the retry interval.
        self._pending_registration: dict[str, float] = {}
        self._refused: dict[str, str] = {}
        # Producer state: one hosted engine per (consumer_engine_id, consumer_tp_rank)
        # key (or plain consumer_engine_id when world_size > 1 for backward compat).
        self._hosts: dict[str, PeerFetchProducerHost] = {}
        # Consumer keys whose copy engine is being built on a background
        # thread; duplicates arriving during the build are ignored because the
        # READY re-answer below covers a lost reply.
        self._building: set[str] = set()
        # The READY payload per hosted consumer key, kept so a duplicate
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
        # A request id is mutable in exactly one consumer engine. In TP=1 DP
        # producer mode, all consumer TP ranks of that engine read the request,
        # so _request_owners stores (consumer_engine_id, consumer_rank, generation)
        # and _warm_done_ranks tracks consumer_tp_rank arrivals per identity.
        self._request_owners: dict[int, tuple[str, int, int]] = {}
        self._request_generations: dict[int, int] = {}
        self._owner_bind_sent: set[int] = set()
        self._owner_bound: set[int] = set()
        self._warm_done_seen: set[tuple[str, int, int, int]] = set()
        self._warm_done_consumer_ranks: dict[tuple[str, int, int, int], set[int]] = {}
        # Resolved producer-slot tensor cache for multi-producer batches.
        self._resolved_slots_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._resolved_slots_pinned: list[torch.Tensor] | None = None
        self._resolved_slots_ring_idx = 0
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
        self._build_serial_lock = threading.Lock()
        # Route 2 NVLS: buffer Decode TP registrations until the full TP group
        # for one consumer engine is present, then start one multicast worker.
        self._nvls_pending: dict[str, dict[int, dict[str, Any]]] = {}
        self._nvls_agents: dict[str, dict[int, str]] = {}
        # WP-O2b: opened CUDA IPC pointers to co-located producers' packed KV
        # storage: engine_id -> (remote_ptr, base_ptr_for_close, nbytes, ext).
        self._remote_packed_ipc: dict[str, tuple[int, int, int, Any]] = {}

    def get_remote_packed_ipc(self, engine_id: str) -> tuple[int, int, Any] | None:
        entry = self._remote_packed_ipc.get(engine_id)
        if entry is None:
            return None
        return entry[0], entry[2], entry[3]

    # --- consumer role -------------------------------------------------- #

    def _host_key(self, consumer_engine_id: str, consumer_tp_rank: int) -> str:
        """Producer-side key for one consumer worker's PeerFetchProducerHost."""
        if self._worker.world_size == 1:
            return f"{consumer_engine_id}:tp{consumer_tp_rank}"
        return consumer_engine_id

    def _lookup_host(
        self, consumer_engine_id: str, consumer_tp_rank: int
    ) -> PeerFetchProducerHost | None:
        """Resolve either a per-TP unicast host or the shared NVLS host."""
        host = self._hosts.get(self._host_key(consumer_engine_id, consumer_tp_rank))
        if host is not None:
            return host
        if self._worker.world_size == 1:
            return self._hosts.get(f"{consumer_engine_id}:nvls")
        return None

    def _remote_agent_for_producer(self, engine_id: str) -> str | None:
        """Resolve the producer NIXL agent name for this consumer rank."""
        agents = self._worker._remote_agents.get(engine_id) or {}
        remote_info = (
            self._worker.transfer_topo.get_engine_info(engine_id)
            if getattr(self._worker, "transfer_topo", None) is not None
            else None
        )
        remote_rank = (
            0
            if (remote_info is not None and remote_info.remote_tp_size == 1)
            or (self._worker.tp_rank not in agents and len(agents) == 1 and 0 in agents)
            else self._worker.tp_rank
        )
        return agents.get(remote_rank)

    def _sync_multi_sessions(self) -> None:
        """Update primary session's active sibling list in slot order."""
        if self._session is None:
            return
        active = [s for s in self._sessions_by_slot if s is not None]
        self._session.set_peer_sessions(active)

    def _get_or_create_slot_session(
        self, engine_id: str
    ) -> tuple[int, PeerFetchSession] | None:
        """Return (slot, session) for ``engine_id``, creating up to 4 sibling
        sessions."""
        existing = self._sessions_by_engine.get(engine_id)
        if existing is not None:
            return existing
        if self._session is None:
            return None
        # Slot 0 is self._session for the first producer engine.
        if self._session_engine_id is None:
            self._session_engine_id = engine_id
            self._sessions_by_engine[engine_id] = (0, self._session)
            self._sessions_by_slot[0] = self._session
            self._sync_multi_sessions()
            return 0, self._session
        # Multi-producer: allocate next free slot [1..3] with a sibling session
        # sharing the exact same staging_buffer and geometry.
        if self._session_template is None:
            return None
        free_slot = next(
            (
                i
                for i in range(1, len(self._sessions_by_slot))
                if self._sessions_by_slot[i] is None
            ),
            None,
        )
        if free_slot is None:
            return None
        tpl = self._session_template
        sibling = PeerFetchSession(
            device=tpl["device"],
            staging_buffer=tpl["staging_buffer"],
            geometry=tpl["geometry"],
            namespace_id=tpl["namespace_id"],
            use_tma=tpl["use_tma"],
            max_pages_per_request=tpl["max_pages_per_request"],
        )
        self._sessions_by_engine[engine_id] = (free_slot, sibling)
        self._sessions_by_slot[free_slot] = sibling
        self._sync_multi_sessions()
        return free_slot, sibling

    @property
    def session(self) -> PeerFetchSession | None:
        return self._session

    @property
    def sessions_by_slot(self) -> tuple[PeerFetchSession | None, ...]:
        return tuple(self._sessions_by_slot)

    def attach_session(self, session: PeerFetchSession) -> None:
        """Adopt the consumer session created when staging was registered."""
        self._session = session
        self._sessions_by_slot[0] = session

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
            geom = PeerFetchGeometry(
                storage_block_size=int(first.storage_block_size),
                payload_bytes=int(first.payload_bytes),
                destination_slot_bytes=int(first.destination_slot_bytes),
            )
            use_tma = get_unified_kv_config().peer_fetch_use_tma
            session = PeerFetchSession(
                device=device,
                staging_buffer=staging_buffer,
                geometry=geom,
                namespace_id=int(namespace_id),
                use_tma=use_tma,
                max_pages_per_request=max_pages,
            )
            self._session_template = {
                "device": device,
                "staging_buffer": staging_buffer,
                "geometry": geom,
                "namespace_id": int(namespace_id),
                "use_tma": use_tma,
                "max_pages_per_request": max_pages,
            }
        except Exception:
            logger.warning(
                "Unified KV peer fetch session could not be created; the "
                "host-mediated path stays in use.",
                exc_info=True,
            )
            return None
        self._session = session
        self._sessions_by_slot[0] = session
        return session

    def resolve_request_ids(self, request_ids: Sequence[str | None]):
        """Map this step's request ordinals to producer request ids.

        Supports both single-producer and multi-producer (up to 4 co-located DP
        producers) batches. Returns None when any request is unknown, unbound,
        or its owning producer session is not READY.
        """
        session = self._session
        if session is None or not session.ready:
            return None
        requests = getattr(self._worker, "_demand_fetch_requests", {})
        ids: list[int] = []
        eng_ids: list[str] = []
        for request_id in request_ids:
            if request_id is None:
                return None
            meta = requests.get(request_id)
            if meta is None or meta.remote is None:
                return None
            eng_id = meta.remote.engine_id
            slot_entry = self._sessions_by_engine.get(eng_id)
            if slot_entry is None:
                if eng_id != self._session_engine_id:
                    return None
                sess = session
            else:
                sess = slot_entry[1]
            if not sess.ready:
                return None
            prefill_request_id = int(meta.remote.prefill_request_id)
            if prefill_request_id <= 0:
                return None
            ids.append(prefill_request_id)
            eng_ids.append(eng_id)
        if not ids:
            return None
        if self._conserve_pool and not self._ensure_owner_bindings(ids, eng_ids):
            return None
        key = tuple(ids)
        cached = self._resolved_ids_cache.get(key)
        if cached is not None:
            return cached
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

    def resolve_request_producer_slots(
        self, request_ids: Sequence[str | None]
    ) -> torch.Tensor | None:
        """Return int32 CUDA tensor of producer slot indices [0..N-1] for each request.

        Returns None in single-producer mode so the legacy fast path is unchanged.
        """
        session = self._session
        if session is None or not session.is_multi_producer:
            return None
        requests = getattr(self._worker, "_demand_fetch_requests", {})
        slots: list[int] = []
        for request_id in request_ids:
            if request_id is None:
                return None
            meta = requests.get(request_id)
            if meta is None or meta.remote is None:
                return None
            entry = self._sessions_by_engine.get(meta.remote.engine_id)
            if entry is None or not entry[1].ready:
                return None
            slots.append(int(entry[0]))
        if not slots:
            return None
        key = tuple(slots)
        cached = self._resolved_slots_cache.get(key)
        if cached is not None:
            return cached
        device = session.staging_device
        if len(slots) <= 64:
            if self._resolved_slots_pinned is None:
                self._resolved_slots_pinned = [
                    torch.empty(64, dtype=torch.int32, pin_memory=True)
                    for _ in range(4)
                ]
            ring = self._resolved_slots_pinned
            buf = ring[self._resolved_slots_ring_idx % len(ring)]
            self._resolved_slots_ring_idx += 1
            pinned = buf[: len(slots)]
            pinned.copy_(torch.as_tensor(slots, dtype=torch.int32))
            result = torch.empty(len(slots), dtype=torch.int32, device=device)
            result.copy_(pinned, non_blocking=True)
        else:
            result = torch.tensor(slots, dtype=torch.int32, device=device)
        if len(self._resolved_slots_cache) >= 32:
            self._resolved_slots_cache.clear()
        self._resolved_slots_cache[key] = result
        return result

    def _ensure_owner_bindings(
        self,
        prefill_request_ids: Sequence[int],
        engine_ids: Sequence[str] | None = None,
    ) -> bool:
        """Bind requests to this consumer before publishing any fetch."""
        if not self._conserve_pool:
            return True
        if self._session is None or not self._session.ready:
            return False
        requests = self._worker._demand_fetch_requests
        to_bind_by_engine: dict[str, list[tuple[int, int]]] = {}
        keys_needed: list[tuple[str, int]] = []
        for idx, request_id in enumerate(prefill_request_ids):
            target_eng = engine_ids[idx] if engine_ids is not None else None
            if target_eng is not None:
                key = (target_eng, request_id)
                keys_needed.append(key)
                if key in self._owner_bound:
                    continue
                meta = next(
                    (
                        candidate
                        for candidate in requests.values()
                        if candidate.remote is not None
                        and candidate.remote.engine_id == target_eng
                        and candidate.remote.prefill_request_id == request_id
                    ),
                    None,
                )
            else:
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
                key = (meta.remote.engine_id, request_id)
                keys_needed.append(key)
                if key in self._owner_bound:
                    continue
            if meta is None or meta.remote is None:
                continue
            eng_id = meta.remote.engine_id
            to_bind_by_engine.setdefault(eng_id, []).append(
                (request_id, int(meta.remote.request_generation))
            )
        if not to_bind_by_engine:
            return all(k in self._owner_bound for k in keys_needed)
        for eng_id, to_bind in to_bind_by_engine.items():
            entry = self._sessions_by_engine.get(eng_id)
            if entry is None or not entry[1].ready:
                continue
            agent_name = self._remote_agent_for_producer(eng_id)
            if agent_name is None:
                raise RuntimeError(
                    f"producer {eng_id!r} has no reachable agent for rank "
                    f"{self._worker.tp_rank}"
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
            self._send(agent_name, UKV_GPU_OWNER_BIND, payload)
            self._owner_bind_sent.update(
                (eng_id, request_id) for request_id, _ in to_bind
            )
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
        eng_id = meta.remote.engine_id
        entry = self._sessions_by_engine.get(eng_id)
        if entry is None:
            if eng_id != self._session_engine_id:
                return None
        elif not entry[1].ready:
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
        eng_id = meta.remote.engine_id
        entry = self._sessions_by_engine.get(eng_id)
        if entry is None:
            # Producer may not have started registration yet when its first
            # request arrives (multi-DP producers register lazily on first
            # request!). Kick off registration now and return False so the
            # caller retries on the next poll until READY.
            if self._session is None:
                raise RuntimeError(
                    "Unified KV conservation requires a peer-fetch session"
                )
            if eng_id in self._refused:
                raise RuntimeError(
                    f"Unified KV peer fetch refused for producer {eng_id!r}: "
                    f"{self._refused[eng_id]}"
                )
            self.request_registration(
                eng_id,
                meta.remote.host,
                int(meta.remote.port),
                int(meta.tp_size),
            )
            return False
        session = entry[1]
        if session.rejected is not None:
            raise RuntimeError(f"Unified KV peer fetch rejected: {session.rejected}")
        if not session.ready:
            # Keep re-sending UKV_GPU_REGISTER periodically until producer
            # finishes its reverse handshake and replies with UKV_GPU_READY.
            self.request_registration(
                eng_id,
                meta.remote.host,
                int(meta.remote.port),
                int(meta.tp_size),
            )
            return False
        return self.ensure_owner_binding(int(meta.remote.prefill_request_id), eng_id)

    def ensure_owner_binding(
        self, prefill_request_id: int, engine_id: str | None = None
    ) -> bool:
        """Return whether one request has an acknowledged owner binding."""
        request_id = int(prefill_request_id)
        key = (engine_id, request_id) if engine_id is not None else request_id
        if key in self._owner_bound or (
            engine_id is None and request_id in self._owner_bound
        ):
            return True
        return self._ensure_owner_bindings(
            (request_id,), engine_ids=((engine_id,) if engine_id is not None else None)
        )

    def request_registration(self, engine_id: str, host: str, port: int, tp_size: int):
        """Ask ``engine_id`` to host a copy engine for this worker's session.

        Supports up to 4 co-located DP producers per consumer worker: each
        producer gets its own PeerFetchSession slot sharing the staging buffer.
        """
        if self._session is None:
            return
        if engine_id in self._refused:
            return
        entry = self._sessions_by_engine.get(engine_id)
        if entry is not None and entry[1].ready:
            return
        now = time.monotonic()
        last_sent = self._pending_registration.get(engine_id)
        if last_sent is not None and now - last_sent < _REGISTRATION_RETRY_INTERVAL_S:
            return

        worker = self._worker
        future = worker._ensure_handshake(engine_id, host, port, tp_size)
        if future is not None:
            return
        agents = worker._remote_agents.get(engine_id)
        if not agents:
            return

        slot_session = self._get_or_create_slot_session(engine_id)
        if slot_session is None:
            self._refused[engine_id] = (
                "this consumer reached the maximum number of paired "
                "producer sessions (4)"
            )
            return
        slot_idx, session = slot_session
        if session.ready:
            return

        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.peer_fetch import local_host_identity

        if get_unified_kv_config().nvls_multicast:
            # Decode must be listening before Prefill connects with the MC FD.
            session.ensure_nvls_listener(
                host_identity=local_host_identity(),
                consumer_engine_id=worker.engine_id,
                tp_rank=worker.tp_rank,
                producer_engine_id=engine_id,
            )

        payload = session.registration_payload()
        payload["consumer_engine_id"] = worker.engine_id
        payload["consumer_tp_rank"] = worker.tp_rank
        payload["consumer_tp_size"] = worker.world_size
        payload.update(self._stage_fields())
        payload["consumer_host"] = worker.side_channel_host
        payload["consumer_port"] = worker.side_channel_port
        notif = _encode(UKV_GPU_REGISTER, payload)
        remote_rank = 0 if tp_size == 1 else worker.tp_rank
        agent_name = agents.get(remote_rank)
        if agent_name is None:
            self._refused[engine_id] = (
                f"producer has no rank {remote_rank} agent to pair with"
            )
            return
        try:
            lock = getattr(worker, "_nixl_lock", None)
            if lock is not None:
                with lock:
                    worker.nixl_wrapper.send_notif(agent_name, notif_msg=notif)
            else:
                worker.nixl_wrapper.send_notif(agent_name, notif_msg=notif)
        except Exception:
            logger.exception(
                "Unified KV peer fetch registration to engine %s failed to send",
                engine_id,
            )
            return
        self._pending_registration[engine_id] = now
        logger.info(
            "Unified KV peer fetch registration sent to engine %s slot %d "
            "(consumer rank %s -> producer rank %s, %dB)",
            engine_id,
            slot_idx,
            worker.tp_rank,
            remote_rank,
            len(notif),
        )

    def _handle_ready(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_READY, notif)
        engine_id = str(payload.get("producer_engine_id", ""))
        self._pending_registration.pop(engine_id, None)
        entry = self._sessions_by_engine.get(engine_id)
        session = entry[1] if entry is not None else self._session
        if session is None:
            logger.warning(
                "Unified KV peer fetch READY from engine %s has no local session",
                engine_id,
            )
            return
        layer_index_by_name = payload.get("layer_index_by_name") or {}
        if not layer_index_by_name:
            session.mark_rejected("producer reported no layer ordinals")
            self._refused[engine_id] = "producer reported no layer ordinals"
            return
        if bool(payload.get("nvls")) and session is not None:
            try:
                session.finish_nvls_bind()
            except Exception as exc:
                session.mark_rejected(f"NVLS bind wait failed: {exc}")
                self._refused[engine_id] = f"NVLS bind wait failed: {exc}"
                return
        session.mark_ready(
            capabilities=payload.get("capabilities") or {},
            layer_index_by_name=layer_index_by_name,
        )
        packed_ipc = payload.get("packed_ipc")
        if (
            isinstance(packed_ipc, dict)
            and engine_id not in self._remote_packed_ipc
            and os.environ.get("UNIFIED_KV_IPC_WARM_PULL", "0") == "1"
            and hasattr(session._ext, "ipc_warm_pull_uniform")
        ):
            try:
                ipc_handle = packed_ipc["handle"]
                ipc_offset = int(packed_ipc["offset"])
                ipc_bytes = int(packed_ipc["bytes"])
                dev_idx = int(session.staging_device.index or 0)
                remote_ptr = int(
                    session._ext.open_region(ipc_handle, ipc_offset, dev_idx)
                )
                self._remote_packed_ipc[engine_id] = (
                    remote_ptr,
                    remote_ptr - ipc_offset,
                    ipc_bytes,
                    session._ext,
                )
                logger.info(
                    "WP-O2b: opened CUDA IPC handle to producer %s packed KV "
                    "pool (device=%d, bytes=%d, ptr=0x%x)",
                    engine_id,
                    dev_idx,
                    ipc_bytes,
                    remote_ptr,
                )
            except Exception as exc:
                logger.warning(
                    "WP-O2b: failed to open CUDA IPC handle to producer %s "
                    "packed KV pool (%r); static warm pull stays on NIXL",
                    engine_id,
                    exc,
                )

    def _handle_reject(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_REJECT, notif)
        engine_id = str(payload.get("producer_engine_id", ""))
        reason = str(payload.get("reason", "unspecified"))
        self._pending_registration.pop(engine_id, None)
        entry = self._sessions_by_engine.get(engine_id)
        session = entry[1] if entry is not None else self._session
        if session is not None and session.ready:
            return
        self._refused[engine_id] = reason
        if self._session_engine_id == engine_id:
            self._session_engine_id = None
        if session is not None:
            session.mark_rejected(reason)

    def _handle_owner_bound(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_BOUND, notif)
        eng_id = str(payload.get("producer_engine_id", ""))
        for item in payload.get("bindings") or ():
            request_id = int(item["prefill_request_id"])
            key = (eng_id, request_id)
            self._owner_bind_sent.add(key)
            self._owner_bound.add(key)

    def _handle_owner_reject(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_REJECT, notif)
        engine_id = str(payload.get("producer_engine_id", ""))
        reason = str(payload.get("reason", "request owner binding rejected"))
        entry = self._sessions_by_engine.get(engine_id)
        session = entry[1] if entry is not None else self._session
        if session is not None and not session.ready:
            session.mark_rejected(reason)
            return
        from vllm.v1.unified_kv.peer_fetch import latch_connector_fault

        latch_connector_fault(
            "owner_reject", f"Unified KV request owner binding failed: {reason}"
        )

    def send_warm_done(self, payload: dict[str, Any]) -> None:
        """Notify the producer that its static warm pages were consumed."""
        engine_id = str(payload["producer_engine_id"])
        agent_name = self._remote_agent_for_producer(engine_id)
        if agent_name is None:
            raise RuntimeError(
                f"producer {engine_id!r} has no reachable agent for rank "
                f"{self._worker.tp_rank}"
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
        consumer_tp_rank = int(payload.get("consumer_tp_rank", -1))
        if self._worker.world_size > 1 and consumer_tp_rank != self._worker.tp_rank:
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {
                    "producer_engine_id": self._worker.engine_id,
                    "reason": f"consumer rank {consumer_tp_rank} "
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
        nvls = payload.get("nvls") or {}
        if bool(nvls.get("enabled")) and self._worker.world_size == 1:
            self._handle_register_nvls(
                payload, consumer_engine_id, consumer_tp_rank, agent_name
            )
            return
        host_key = self._host_key(consumer_engine_id, consumer_tp_rank)
        with self._hosts_lock:
            ready_payload = self._ready_payloads.get(host_key)
            if ready_payload is not None:
                self._send(agent_name, UKV_GPU_READY, ready_payload)
                return
            if host_key in self._building:
                return
            self._building.add(host_key)
        threading.Thread(
            target=self._build_host,
            args=(payload, consumer_engine_id, host_key, agent_name),
            name=f"ukv-peer-fetch-build-{self._worker.tp_rank}-{consumer_tp_rank}",
            daemon=True,
        ).start()

    def _handle_register_nvls(
        self,
        payload: dict[str, Any],
        consumer_engine_id: str,
        consumer_tp_rank: int,
        agent_name: str,
    ) -> None:
        """Buffer Decode TP registrations until the full TP group is present."""
        tp_size = int(payload.get("consumer_tp_size", 1))
        nvls = payload.get("nvls") or {}
        if tp_size < 1 or not nvls.get("fd_socket"):
            self._send(
                agent_name,
                UKV_GPU_REJECT,
                {
                    "producer_engine_id": self._worker.engine_id,
                    "reason": "NVLS registration missing fd_socket or tp_size",
                },
            )
            return
        host_key = f"{consumer_engine_id}:nvls"
        with self._hosts_lock:
            ready_payload = self._ready_payloads.get(host_key)
            if ready_payload is not None:
                # Per-TP READY copy so each Decode session marks ready.
                per_tp = dict(ready_payload)
                per_tp["consumer_tp_rank"] = int(consumer_tp_rank)
                self._send(agent_name, UKV_GPU_READY, per_tp)
                return
            if host_key in self._building:
                return
            pending = self._nvls_pending.setdefault(consumer_engine_id, {})
            agents = self._nvls_agents.setdefault(consumer_engine_id, {})
            pending[int(consumer_tp_rank)] = payload
            agents[int(consumer_tp_rank)] = agent_name
            if len(pending) < tp_size:
                logger.info(
                    "Unified KV NVLS registration %s tp%d/%d buffered",
                    consumer_engine_id,
                    consumer_tp_rank,
                    tp_size,
                )
                return
            self._building.add(host_key)
            regs = dict(pending)
            agent_map = dict(agents)
            pending.clear()
        threading.Thread(
            target=self._build_nvls_host,
            args=(regs, agent_map, consumer_engine_id, host_key, tp_size),
            name=f"ukv-nvls-build-{self._worker.tp_rank}",
            daemon=True,
        ).start()

    def _build_nvls_host(
        self,
        regs: dict[int, dict[str, Any]],
        agent_map: dict[int, str],
        consumer_engine_id: str,
        host_key: str,
        tp_size: int,
    ) -> None:
        """Create one MC object for K Decode TPs and start the NVLS worker."""
        from pathlib import Path

        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.nvls_fd_broker import prefill_distribute_mc_fd

        config = get_unified_kv_config()
        reject_reason: str | None = None
        ready_payload: dict[str, Any] | None = None
        try:
            if sorted(regs.keys()) != list(range(tp_size)):
                raise PeerFetchRejected(
                    f"NVLS incomplete TP ranks {sorted(regs.keys())} for size {tp_size}"
                )
            alloc_bytes = int(regs[0]["nvls"]["alloc_bytes"])
            for rank, reg in regs.items():
                if int(reg["nvls"]["alloc_bytes"]) != alloc_bytes:
                    raise PeerFetchRejected(
                        f"NVLS alloc_bytes disagree across Decode TP ranks "
                        f"(tp0={alloc_bytes}, tp{rank}={reg['nvls']['alloc_bytes']})"
                    )
            with self._build_serial_lock:
                current_platform.set_device(self._worker.device_id)
                torch.accelerator.empty_cache()
                layout = self.packed_layout()
                host = PeerFetchProducerHost(
                    prefill_device=self._worker.device_id,
                    consumer_engine_id=host_key,
                )
                # Peer-access / MPS gates against every Decode GPU UUID.
                caps_by_rank: dict[int, dict[str, Any]] = {}
                decode_devices: list[int] = []
                for rank in range(tp_size):
                    decode_device, capabilities = host.check_pairing(
                        regs[rank], layout=layout
                    )
                    caps_by_rank[rank] = capabilities
                    decode_devices.append(int(decode_device))

                ext = host._ext  # noqa: SLF001 — NVLS setup shares the host ext
                num_devices = int(config.nvls_num_devices) or (1 + tp_size)
                mc_obj_id, mc_fd = ext.nvls_create_multicast(alloc_bytes, num_devices)
                ext.nvls_add_device(mc_obj_id, self._worker.device_id)
                socket_paths = [
                    (rank, Path(str(regs[rank]["nvls"]["fd_socket"])))
                    for rank in range(tp_size)
                ]
                phys_fds: dict[int, int] = {}
                try:
                    phys_fds = prefill_distribute_mc_fd(
                        socket_paths=socket_paths,
                        mc_fd=int(mc_fd),
                        alloc_bytes=alloc_bytes,
                    )
                finally:
                    with contextlib.suppress(OSError):
                        os.close(int(mc_fd))
                # Fresh FD for the MPS child (parent closed the distribute FD).
                child_mc_fd = int(ext.nvls_export_fd(mc_obj_id))
                try:
                    ready = host.start_nvls(
                        regs,
                        decode_devices=decode_devices,
                        layout=layout,
                        capabilities=caps_by_rank[0],
                        mc_fd=child_mc_fd,
                        staging_phys_fds=[phys_fds[r] for r in range(tp_size)],
                        mc_alloc_bytes=alloc_bytes,
                        persistent_ctas=int(config.nvls_persistent_ctas),
                        gather_grace_us=int(config.nvls_gather_grace_us),
                    )
                finally:
                    with contextlib.suppress(OSError):
                        os.close(child_mc_fd)
                    for pfd in phys_fds.values():
                        with contextlib.suppress(OSError):
                            os.close(int(pfd))
            ready_payload = {
                "producer_engine_id": self._worker.engine_id,
                "capabilities": dict(ready.get("capabilities") or {}),
                "layer_index_by_name": dict(layout.layer_index_by_name),
                "persistent_ctas": int(ready.get("persistent_ctas", 0)),
                "use_tma": bool(ready.get("use_tma", False)),
                "nvls": True,
            }
            try:
                p_handle, p_offset, _ = host._ext.export_region(int(layout.pointer))
                ready_payload["packed_ipc"] = {
                    "handle": p_handle,
                    "offset": int(p_offset),
                    "bytes": int(layout.total_bytes),
                }
            except Exception:
                logger.debug(
                    "WP-O2b: failed to export packed KV IPC handle (NVLS)",
                    exc_info=True,
                )
            with self._hosts_lock:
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
                self._hosts[host_key] = host
                self._ready_payloads[host_key] = ready_payload
        except PeerFetchRejected as reason:
            reject_reason = str(reason)
            logger.info(
                "Unified KV NVLS registration from %s refused: %s",
                host_key,
                reason,
            )
        except Exception as error:
            reject_reason = f"NVLS engine start failed: {error!r}"
            logger.exception("Unified KV NVLS engine for %s failed to start", host_key)
        finally:
            self._building.discard(host_key)

        for rank, agent_name in agent_map.items():
            if reject_reason is not None:
                self._send(
                    agent_name,
                    UKV_GPU_REJECT,
                    {
                        "producer_engine_id": self._worker.engine_id,
                        "reason": reject_reason,
                    },
                )
            elif ready_payload is not None:
                per_tp = dict(ready_payload)
                per_tp["consumer_tp_rank"] = int(rank)
                self._send(agent_name, UKV_GPU_READY, per_tp)

    def _build_host(
        self,
        payload: dict[str, Any],
        consumer_engine_id: str,
        host_key: str,
        agent_name: str,
    ) -> None:
        """Build the copy engine off the step path, then answer READY/REJECT."""
        try:
            # Serialize MPS copy-engine spawns on this producer GPU so concurrent
            # registrations from 4 consumer TP ranks do not stampede CUDA IPC /
            # MPS server context creation.
            # Release unused PyTorch caching-allocator blocks before spawning
            # an MPS copy-engine child so the new CUDA context (~400 MiB) +
            # persistent kernel allocations never OOM when hosting 4 consumers.
            with self._build_serial_lock:
                current_platform.set_device(self._worker.device_id)
                torch.accelerator.empty_cache()
                layout = self.packed_layout()
                host = PeerFetchProducerHost(
                    prefill_device=self._worker.device_id,
                    consumer_engine_id=host_key,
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
                host_key,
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
            logger.exception(
                "Unified KV peer fetch engine for %s failed to start",
                host_key,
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
            self._building.discard(host_key)

        ready_payload = {
            "producer_engine_id": self._worker.engine_id,
            "capabilities": dict(ready.get("capabilities") or {}),
            "layer_index_by_name": dict(layout.layer_index_by_name),
            "persistent_ctas": int(ready.get("persistent_ctas", 0)),
            "use_tma": bool(ready.get("use_tma", False)),
        }
        try:
            p_handle, p_offset, _ = host._ext.export_region(int(layout.pointer))
            ready_payload["packed_ipc"] = {
                "handle": p_handle,
                "offset": int(p_offset),
                "bytes": int(layout.total_bytes),
            }
        except Exception:
            logger.debug(
                "WP-O2b: failed to export packed KV IPC handle",
                exc_info=True,
            )
        with self._hosts_lock:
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
            self._hosts[host_key] = host
            self._ready_payloads[host_key] = ready_payload
        self._send(agent_name, UKV_GPU_READY, ready_payload)

    def _hosts_for_consumer_engine(self, consumer_engine_id: str) -> list[Any]:
        """Return all ready producer hosts serving ``consumer_engine_id``."""
        if self._worker.world_size == 1:
            prefix = f"{consumer_engine_id}:tp"
            nvls_key = f"{consumer_engine_id}:nvls"
            return [
                h
                for k, h in self._hosts.items()
                if (k in (consumer_engine_id, nvls_key) or k.startswith(prefix))
                and h.ready
            ]
        h = self._hosts.get(consumer_engine_id)
        return [h] if (h is not None and h.ready) else []

    def _handle_owner_bind(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_OWNER_BIND, notif)
        consumer_engine_id = str(payload.get("consumer_engine_id", ""))
        consumer_tp_rank = int(payload.get("consumer_tp_rank", -1))
        consumer_tp_size = int(payload.get("consumer_tp_size", -1))
        consumer_rank = _consumer_worker_rank(payload, consumer_tp_size)
        owner_rank = -1 if self._worker.world_size == 1 else consumer_rank
        agent_name = self._consumer_agent(payload)
        if agent_name is None:
            return
        export_gate = peek_handoff_export_gate()
        with self._hosts_lock:
            host = self._lookup_host(consumer_engine_id, consumer_tp_rank)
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
            if self._worker.world_size > 1 and (
                consumer_tp_rank != self._worker.tp_rank
                or consumer_tp_size != self._worker.world_size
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
                    owner_rank,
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
                    continue
                if export_gate is not None and not export_gate.may_bind(request_id):
                    continue
                self._request_owners[request_id] = (
                    consumer_engine_id,
                    owner_rank,
                    generation,
                )
                self._request_generations[request_id] = generation
                # Install rows into this consumer TP rank's host if not yet installed
                # (in TP=1 DP producer mode, 4 consumer TP ranks each bind separately).
                if rows is not None and not host.installs(request_id):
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
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(rows, reference_rows)) if a != b),
                    min(len(rows), len(reference_rows)),
                )
                raise RuntimeError(
                    "Unified KV peer fetch installs one representative row "
                    f"list, but group {group_id} disagrees with group "
                    f"{reference_group} for request {prefill_request_id}: "
                    f"{len(rows)} vs {len(reference_rows)} rows, first "
                    f"difference at index {first_diff}."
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
        pages = (
            {} if self._conserve_pool else history.setdefault(prefill_request_id, {})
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
        received = time.time()
        payload = _decode(UKV_WARM_DONE, notif)
        consumer_engine_id = str(payload.get("consumer_engine_id", ""))
        consumer_tp_rank = int(payload.get("consumer_tp_rank", -1))
        expected_tp_size = int(payload.get("expected_tp_size", -1))
        # Every (pp, tp) producer worker must release before the scheduler
        # may free a block; single-stage consumers omit the field.
        expected_world_size = int(payload.get("expected_world_size", expected_tp_size))
        consumer_rank = _consumer_worker_rank(payload, expected_tp_size)
        is_dp_tp1 = self._worker.world_size == 1
        owner_rank = -1 if is_dp_tp1 else consumer_rank
        prefill_request_id = int(payload.get("prefill_request_id", 0))
        generation = int(payload.get("request_generation", -1))
        epoch = int(payload.get("handoff_epoch", -1))
        request_id = str(payload.get("producer_request_id", ""))
        agent_name = self._consumer_agent(payload)
        if agent_name is None:
            return
        identity = (request_id, prefill_request_id, generation, epoch)
        with self._hosts_lock:
            if not is_dp_tp1 and expected_tp_size != self._worker.world_size:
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
            if (
                not is_dp_tp1
                and stage_reason is None
                and expected_world_size
                != (self._worker_stage()[1] * self._worker.world_size)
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
                    logger.info(
                        "UKV warm completion self-healed the missing owner "
                        "binding for request %d (generation %d)",
                        prefill_request_id,
                        generation,
                    )
                    self._request_owners[prefill_request_id] = (
                        consumer_engine_id,
                        owner_rank,
                        generation,
                    )
                    self._request_generations[prefill_request_id] = generation
                    host = self._lookup_host(consumer_engine_id, consumer_tp_rank)
                    if (
                        host is not None
                        and host.ready
                        and not host.installs(prefill_request_id)
                    ):
                        self._install_rows(host, prefill_request_id, rows, generation)
                elif owner != (consumer_engine_id, owner_rank, generation):
                    self._send(
                        agent_name,
                        UKV_WARM_REJECT,
                        {
                            "producer_engine_id": self._worker.engine_id,
                            "reason": "warm completion owner identity mismatch",
                        },
                    )
                    return
                elif is_dp_tp1:
                    host = self._lookup_host(consumer_engine_id, consumer_tp_rank)
                    rows = self._page_table.get(prefill_request_id)
                    if (
                        host is not None
                        and host.ready
                        and rows is not None
                        and not host.installs(prefill_request_id)
                    ):
                        self._install_rows(host, prefill_request_id, rows, generation)
            if identity not in self._warm_done_seen:
                host = self._lookup_host(consumer_engine_id, consumer_tp_rank)
                is_shared_nvls_host = is_dp_tp1 and host is self._hosts.get(
                    f"{consumer_engine_id}:nvls"
                )
                # Fast path for Route 2 NVLS shared host: all K consumer TP
                # ranks send identical WARM_DONE page tables. Wait until the
                # final TP rank arrives before parsing ~68K page IDs so the
                # first K-1 notifications do not burn Python GIL time.
                ready_to_record = True
                if is_dp_tp1 and expected_tp_size > 1 and is_shared_nvls_host:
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
                    seen_ranks = self._warm_done_consumer_ranks.setdefault(
                        identity, set()
                    )
                    seen_ranks.add(consumer_tp_rank)
                    if len(seen_ranks) < expected_tp_size:
                        ready_to_record = False
                    else:
                        self._warm_done_consumer_ranks.pop(identity, None)
                if not (is_shared_nvls_host and not ready_to_record):
                    raw_pages_by_group = payload.get("pages_by_group") or {}
                    pages_by_group = {
                        int(group_id): tuple(sorted(set(pages)))
                        for group_id, pages in raw_pages_by_group.items()
                    }
                    raw_decode_owned = payload.get("decode_owned_pages_by_group")
                    legacy_ownership = raw_decode_owned is None
                    if legacy_ownership or raw_decode_owned == raw_pages_by_group:
                        decode_owned_pages_by_group = pages_by_group
                    else:
                        decode_owned_pages_by_group = {
                            int(group_id): tuple(sorted(set(pages)))
                            for group_id, pages in raw_decode_owned.items()
                        }
                        if any(
                            group_id not in pages_by_group
                            or not set(pages).issubset(pages_by_group[group_id])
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
                        marks_or_reason = self._layer_marks(decode_owned_pages_by_group)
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
                    if is_dp_tp1 and expected_tp_size > 1 and not is_shared_nvls_host:
                        seen_ranks = self._warm_done_consumer_ranks.setdefault(
                            identity, set()
                        )
                        seen_ranks.add(consumer_tp_rank)
                        if len(seen_ranks) < expected_tp_size:
                            ready_to_record = False
                        else:
                            self._warm_done_consumer_ranks.pop(identity, None)
                    if not is_shared_nvls_host or ready_to_record:
                        if self._conserve_pool:
                            host.mark_layers_decode(
                                prefill_request_id, marks, timeout=timeout
                            )
                            if _os.environ.get("UNIFIED_KV_WARM_TIMING") == "1":
                                logger.info(
                                    "ukvwarmp %s",
                                    json.dumps(
                                        {
                                            "id": request_id,
                                            "rank": unified_kv_worker_rank(self._worker),
                                            "received": received,
                                            "marked": time.time(),
                                            "rows": sum(len(pages) for _, pages in marks),
                                        }
                                    ),
                                )
                        else:
                            for layer_index, pages in marks:
                                if pages:
                                    host.mark_pages_decode(
                                        prefill_request_id,
                                        pages,
                                        layer_index=layer_index,
                                        timeout=timeout,
                                    )
                    if ready_to_record:
                        self._warm_done_seen.add(identity)
                        record = getattr(
                            self._worker, "record_unified_kv_warm_release", None
                        )
                        if record is None:
                            raise RuntimeError(
                                "producer worker cannot record Unified KV warm release"
                            )
                        rec_expected_tp = (
                            self._worker.world_size if is_dp_tp1 else expected_tp_size
                        )
                        rec_expected_world = (
                            self._worker_stage()[1] * self._worker.world_size
                            if is_dp_tp1
                            else expected_world_size
                        )
                        record(
                            request_id=request_id,
                            prefill_request_id=prefill_request_id,
                            request_generation=generation,
                            handoff_epoch=epoch,
                            consumer_engine_id=consumer_engine_id,
                            consumer_tp_rank=-1 if is_dp_tp1 else consumer_tp_rank,
                            expected_tp_size=rec_expected_tp,
                            pages_by_group=pages_by_group,
                            decode_owned_pages_by_group=decode_owned_pages_by_group,
                            expected_world_size=rec_expected_world,
                            _already_validated=True,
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
                    # Consumer terminal notifications retire the request on the
                    # producer via done_sending without sending a separate
                    # owner-unbind message, so _request_owners is cleaned up
                    # right here on every normal completion. Keep at debug.
                    logger.debug(
                        "UKV retiring request %d and clearing consumer owner binding",
                        prefill_request_id,
                    )
                self._page_table.pop(int(prefill_request_id), None)
                self._page_hash_history.pop(int(prefill_request_id), None)
                self._request_owners.pop(int(prefill_request_id), None)
                self._request_generations.pop(int(prefill_request_id), None)
                self._owner_bind_sent.discard(int(prefill_request_id))
                self._owner_bound.discard(int(prefill_request_id))
            for host_key, host in list(self._hosts.items()):
                if not host.ready:
                    continue
                host_engine = (
                    host_key.split(":tp", 1)[0]
                    if self._worker.world_size == 1 and ":tp" in host_key
                    else host.consumer_engine_id
                )
                for prefill_request_id, block_ids in installs.items():
                    owner = self._request_owners.get(int(prefill_request_id))
                    if self._conserve_pool and (
                        owner is None or owner[0] != host_engine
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
        """Mark producer rows decode-owned on the bound consumer host(s)."""
        if not self._conserve_pool:
            raise RuntimeError("request ownership transfer requires conservation")
        binding = self._request_owners.get(int(prefill_request_id))
        if binding is None:
            raise RuntimeError(
                f"request {prefill_request_id} has no consumer owner binding"
            )
        hosts = self._hosts_for_consumer_engine(binding[0])
        if not hosts:
            raise RuntimeError(
                f"owner host {binding[0]!r} is not READY for request "
                f"{prefill_request_id}"
            )
        marked = 0
        for host in hosts:
            marked = host.mark_pages_decode(
                prefill_request_id, logical_page_ids, layer_index=layer_index
            )
        return marked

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
            self._warm_done_consumer_ranks.clear()
        for _, base_ptr, _, ext in list(self._remote_packed_ipc.values()):
            try:
                ext.close_region(base_ptr)
            except Exception:
                logger.debug("WP-O2b: close_region failed", exc_info=True)
        self._remote_packed_ipc.clear()
        for host in hosts:
            try:
                host.close()
            except Exception:
                logger.debug("Unified KV peer fetch host close failed", exc_info=True)
        for slot_sess in list(self._sessions_by_slot):
            if slot_sess is None or slot_sess is self._session:
                continue
            try:
                slot_sess.close()
            except Exception:
                logger.debug("Sibling peer-fetch session close failed", exc_info=True)
        self._sessions_by_engine.clear()
        self._sessions_by_slot = [None] * 4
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

    def retire_request_owner(
        self, prefill_request_id: int, engine_id: str | None = None
    ) -> None:
        """Forget the consumer-side binding after terminal request cleanup."""
        rid = int(prefill_request_id)
        if engine_id is not None:
            self._owner_bind_sent.discard((engine_id, rid))
            self._owner_bound.discard((engine_id, rid))
        else:
            self._owner_bind_sent = {
                k
                for k in self._owner_bind_sent
                if not (isinstance(k, tuple) and k[1] == rid) and k != rid
            }
            self._owner_bound = {
                k
                for k in self._owner_bound
                if not (isinstance(k, tuple) and k[1] == rid) and k != rid
            }

    def _consumer_agent(self, payload: dict[str, Any]) -> str | None:
        engine_id = str(payload.get("consumer_engine_id", ""))
        agents = self._worker._remote_agents.get(engine_id) or {}
        return agents.get(int(payload.get("consumer_tp_rank", self._worker.tp_rank)))

    def _send(self, agent_name: str, prefix: bytes, payload: dict[str, Any]) -> None:
        try:
            lock = getattr(self._worker, "_nixl_lock", None)
            msg = _encode(prefix, payload)
            if lock is not None:
                with lock:
                    self._worker.nixl_wrapper.send_notif(agent_name, notif_msg=msg)
            else:
                self._worker.nixl_wrapper.send_notif(agent_name, notif_msg=msg)
        except Exception:
            logger.exception(
                "Unified KV peer fetch failed to send %s to %s",
                prefix.decode().rstrip(":"),
                agent_name,
            )
