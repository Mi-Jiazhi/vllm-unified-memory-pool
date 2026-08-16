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

import threading
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_FAULT,
    UKV_GPU_READY,
    UKV_GPU_REGISTER,
    UKV_GPU_REJECT,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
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
        requests = self._worker._demand_fetch_requests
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

    def _handle_fault(self, notif: bytes) -> None:
        payload = _decode(UKV_GPU_FAULT, notif)
        # §9 step 9: after READY there is no fallback, so a producer-side engine
        # failure cannot be downgraded to a warning.
        raise RuntimeError(
            "Unified KV peer fetch engine on producer "
            f"{payload.get('producer_engine_id')} faulted: "
            f"{payload.get('reason')}"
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
                host.install_request(int(prefill_request_id), block_ids)
            self._hosts[consumer_engine_id] = host
            self._ready_payloads[consumer_engine_id] = ready_payload
        self._send(agent_name, UKV_GPU_READY, ready_payload)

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
        # layers (the configured CSA storage page) join the fast path, so the
        # engine's layer-offset table and ordinal map describe those layers only.
        # Full-attention caches at the default page stay on the host path.
        ordered = sorted(regions.values(), key=lambda region: region.region_ordinal)
        ordered = [
            region
            for region in ordered
            if self._storage_block_size(region.layer_name) == target_page
        ]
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
        )

    def _storage_block_size(self, layer_name: str) -> int:
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

        spec = self._worker._layer_specs.get(layer_name)
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.kv_cache_specs[layer_name]
        size = getattr(spec, "storage_block_size", None)
        if not size:
            raise PeerFetchRejected(
                f"producer layer {layer_name!r} has no storage page size"
            )
        return int(size)

    def apply_page_table_updates(
        self, installs: dict[int, Any], removals: tuple[int, ...]
    ) -> None:
        """Push §5.2 request-table updates into every hosted engine.

        The table is keyed by the producer's own request ids, so one update
        applies to every consumer this worker serves. Updates are also folded
        into the shadow table: installs are drained from the scheduler exactly
        once, so a host built later (or still building) only ever sees them
        via the shadow replay in ``_build_host``.
        """
        if not installs and not removals:
            return
        with self._hosts_lock:
            for prefill_request_id, block_ids in installs.items():
                self._page_table[int(prefill_request_id)] = block_ids
            for prefill_request_id in removals:
                self._page_table.pop(int(prefill_request_id), None)
            for host in list(self._hosts.values()):
                if not host.ready:
                    continue
                for prefill_request_id, block_ids in installs.items():
                    host.install_request(int(prefill_request_id), block_ids)
                for prefill_request_id in removals:
                    host.remove_request(int(prefill_request_id))

    def check_alive(self) -> None:
        for host in list(self._hosts.values()):
            host.check_alive()

    # --- routing and teardown ------------------------------------------- #

    def handle_notification(self, notif: bytes) -> bool:
        """Consume one NIXL notification. Returns True if it was ours."""
        if notif.startswith(UKV_GPU_REGISTER):
            self._handle_register(notif)
        elif notif.startswith(UKV_GPU_READY):
            self._handle_ready(notif)
        elif notif.startswith(UKV_GPU_REJECT):
            self._handle_reject(notif)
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
        for host in hosts:
            try:
                host.close()
            except Exception:
                logger.debug("Unified KV peer fetch host close failed", exc_info=True)
        if self._session is not None:
            self._session.close()
            self._session = None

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
