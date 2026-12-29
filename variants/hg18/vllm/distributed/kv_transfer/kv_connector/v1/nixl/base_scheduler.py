# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base scheduler-side logic for the NIXL connector."""

import json
import os
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import zmq

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    yield_req_data,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    HeartbeatInfo,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.unified_kv.early_install import (
    EARLY_INSTALL_STATS,
    EarlyInstall,
    as_rows,
    compare_early_rows,
    permute_rows,
)
from vllm.v1.unified_kv.handoff import get_unified_kv_request_handoff
from vllm.v1.unified_kv.import_handoff import (
    imported_c4a_bundle_frames,
    imported_warm_pages,
    is_unified_kv_import,
)
from vllm.v1.unified_kv.static_transfer import (
    StaticWarmTransferSpec,
    build_static_warm_group_transfer_plan,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request
    from vllm.v1.unified_kv.c4a_permutation import (
        C4APermutationPlan,
        C4APermuteSpec,
        ProducerLayerGeometry,
    )

logger = init_logger(__name__)

# UNIFIED_KV_WARM_RELEASE_TRACE=1 logs the worker ranks behind every warm
# release the scheduler admits.
_WARM_RELEASE_TRACE = os.environ.get("UNIFIED_KV_WARM_RELEASE_TRACE") == "1"


def _producer_layer_geometry(owner: Any) -> "ProducerLayerGeometry":
    """Return the owner's per-layer handoff geometry, rebuilt on config change."""
    from vllm.v1.unified_kv.c4a_permutation import build_producer_layer_geometry
    from vllm.v1.unified_kv.config import get_unified_kv_config

    config = get_unified_kv_config()
    cached = getattr(owner, "_producer_layer_geometry_cache", None)
    if cached is None or cached[0] is not config:
        cached = (config, build_producer_layer_geometry(config, owner.kv_cache_config))
        owner._producer_layer_geometry_cache = cached
    return cached[1]


def _finalize_producer_warm_pages(
    owner: Any, request: "Request", candidates: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Finalize a producer request's partial warm sets from its candidates."""
    geometry = _producer_layer_geometry(owner)
    missing = geometry.partial_layers - set(candidates)
    if missing:
        raise RuntimeError(
            "Missing Unified KV warm candidates for producer request "
            f"{request.request_id!r}: {sorted(missing)!r}."
        )
    return geometry.finalize_partial_warm_pages(
        {
            layer_name: candidates[layer_name].compressed_topk_indices
            for layer_name in geometry.partial_layers
        },
        num_prompt_tokens=request.num_prompt_tokens,
    )


class NixlBaseConnectorScheduler:
    """Base implementation of Scheduler side methods shared by pull and push."""

    early_peer_fetch_install_mode: str = "0"

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.engine_id: EngineId = engine_id
        self.kv_cache_config = kv_cache_config
        self.side_channel_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        self.side_channel_port = (
            envs.VLLM_NIXL_SIDE_CHANNEL_PORT
            + vllm_config.parallel_config.data_parallel_index
        )
        assert vllm_config.kv_transfer_config is not None
        self._kv_lease_duration: int = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_lease_duration", 30
            )
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._heartbeat_interval = self._kv_lease_duration // 6
        if current_platform.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = (
                vllm_config.kv_transfer_config.kv_buffer_device == "cpu"
            )
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            # Also handle unlikely SW-only model case instead of checking num_groups>1.
            and any(
                not isinstance(g.kv_cache_spec, FullAttentionSpec)
                for g in kv_cache_config.kv_cache_groups
            )
        )
        self._has_mamba = any(
            isinstance(g.kv_cache_spec, MambaSpec)
            for g in kv_cache_config.kv_cache_groups
        )

        logger.info("Initializing NIXL Scheduler %s", engine_id)
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            logger.info("Hybrid Memory Allocator is enabled with NIXL")

        # Background thread for handling new handshake requests.
        self._nixl_handshake_listener_t: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, BlockIds]] = {}
        self._reqs_need_save: dict[ReqId, Request] = {}
        # Reqs to send and their expiration time
        self._reqs_need_send: dict[ReqId, float] = {}
        self._reqs_in_batch: set[ReqId] = set()
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[ReqId] = set()

        # Heartbeat tracking: requests needing periodic lease-renewal heartbeats to
        # remote P-side, stored as ready-to-send HeartbeatInfo grouped by remote engine
        self._heartbeat_by_engine: dict[EngineId, HeartbeatInfo] = {}
        # Reverse lookup: local req_id -> (engine_id, remote_req_id) for O(1) removal
        self._heartbeat_req_engine: dict[ReqId, tuple[EngineId, ReqId]] = {}
        from vllm.v1.unified_kv.config import get_unified_kv_config

        self._unified_kv_demand_enabled = (
            get_unified_kv_config().split_attention_enabled
        )
        self._unified_kv_partial_reqs: set[ReqId] = set()
        self._unified_kv_warm_candidates = {}
        self._unified_kv_producer_handoffs = {}
        from vllm.v1.unified_kv.c4a_permutation import (
            producer_c4a_permutation_active,
        )

        self._c4a_permute_enabled = producer_c4a_permutation_active(
            vllm_config, kv_cache_config
        )
        self._next_c4a_permute_epoch = 1
        # Specs the workers were (or will be) told to apply, until the
        # request publishes or is discarded; digests are per TP rank.
        self._c4a_permute_specs: dict[ReqId, C4APermuteSpec] = {}
        self._c4a_permute_unsent: dict[ReqId, C4APermuteSpec] = {}
        self._c4a_permute_digests: dict[ReqId, dict[int, int]] = {}
        self._c4a_permute_conflicts: set[ReqId] = set()
        self._verified_c4a_epochs: dict[ReqId, int] = {}
        self._pending_c4a_commits: list[tuple[ReqId, int]] = []
        self._pending_c4a_discards: list[tuple[ReqId, int]] = []
        self._prepared_producer_handoffs: dict[ReqId, Any] = {}
        # Monotonic 64-bit producer request ids (§5.1). Never reused, so no
        # generation counter is needed to distinguish a retired id from a live
        # one; the peer-fetch kernel faults on an id it no longer holds.
        self._next_prefill_request_id: int = 1
        self._prefill_request_ids: dict[ReqId, int] = {}
        # §5.2: the producer's page table is worker state, so the scheduler only
        # queues the updates the copy engine's process must apply.
        self._unified_kv_peer_fetch_enabled = get_unified_kv_config().peer_fetch_enabled
        self._pending_peer_fetch_installs: dict[int, BlockIds] = {}
        self._pending_peer_fetch_removals: set[int] = set()
        # prefill_request_id -> request id of a handoff export the request's
        # owner binding must wait for; pushed with the page-table installs.
        self._pending_peer_fetch_export_holds: dict[int, ReqId] = {}
        self._peer_fetch_ids_by_request: dict[ReqId, int] = {}
        from vllm.v1.unified_kv.config import early_peer_fetch_install_mode

        self.early_peer_fetch_install_mode = early_peer_fetch_install_mode(
            get_unified_kv_config()
        )
        # Requests whose rows went out with their final prefill chunk, until
        # their handoff (or retirement) settles them.
        self._early_peer_fetch_installs: dict[ReqId, EarlyInstall] = {}
        # Early export holds whose handoff queued no export.
        self._pending_peer_fetch_export_hold_cancels: set[int] = set()
        self._last_worker_meta: object | None = None
        self._pending_unified_kv_admission_commands = {}
        self._pending_unified_kv_warm_releases: dict[tuple, Any] = {}
        # Ranks that have reported each not-yet-complete release, accumulated
        # across steps until the expected worker count is reached.
        self._unified_kv_warm_release_ranks: dict[tuple, set[int]] = {}
        # Producer APC: writeback-swapped producer blocks awaiting eviction,
        # and whether any engine ring overflowed (lost ids → full clear).
        self._pending_unified_kv_swapped_blocks: set[tuple[int, int]] = set()
        self._unified_kv_swapped_ring_overflowed: bool = False
        self._last_heartbeat_time: float = 0.0

        # Gather Sliding Window sizes for each kv cache group (if any) in number of
        # blocks per KV cache group. This is used to clip the local attention window.
        sw_sizes_tokens: list[tuple[int, int]] = [
            (g.kv_cache_spec.sliding_window, g.kv_cache_spec.block_size)
            if isinstance(g.kv_cache_spec, SlidingWindowSpec)
            else (0, self.block_size)
            for g in kv_cache_config.kv_cache_groups
        ]
        # cdiv(n_tokens, block_size) gives blocks/window; add 1 to conservatively
        # account for boundary overlap eg window isn't fully aligned with blocks.
        self.blocks_per_sw = [
            cdiv(n_tokens, block_size) + 1 if n_tokens else 0
            for n_tokens, block_size in sw_sizes_tokens
        ]

        # Threshold to decide whether to compute kv cache locally
        # or pull from a remote node: minimum number of remote
        # tokens to amortize the xfer latencies
        self.kv_recompute_threshold: int = int(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_recompute_threshold", 64
            )
        )

        # Bi-directional KV transfer feature supports KV block
        # transfers from D node to P node
        self.is_bidirectional_kv_xfer_enabled = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )
        self.decoder_kv_blocks_ttl = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "decoder_kv_blocks_ttl", 480
            )
        )

        if self.is_bidirectional_kv_xfer_enabled and self.kv_recompute_threshold > 0:
            logger.info(
                "Bidirectional KV transfer is enabled and the kv "
                "recompute threshold is set to %d tokens."
                "KV blocks on D are released after a TTL of %d seconds.",
                self.kv_recompute_threshold,
                self.decoder_kv_blocks_ttl,
            )

    def shutdown(self):
        self._stop_event.set()
        if self._nixl_handshake_listener_t is not None:
            self._nixl_handshake_listener_t.join()
            self._nixl_handshake_listener_t = None

    def on_new_request(self, request: "Request") -> None:
        """Track a request that may need heartbeats."""
        params = request.kv_transfer_params
        # NOTE (NickLucche) This excludes request meant for P, ie heartbeats are
        # effectively disabled for Bidirectional KV transfer.
        if params is None or not params.get("do_remote_prefill"):
            return
        if request.abort_immediately:
            # Synthetic cleanup notification for a request the API server
            # rejected before admission: it carries the serving-layer body id,
            # not the engine id the handoff was issued to, so the ownership
            # check would spuriously fail and kill the engine. The request
            # never runs; the free path in request_finished keys off the
            # remote ids inside params, not the local request id.
            handoff = get_unified_kv_request_handoff(params)
        else:
            handoff = get_unified_kv_request_handoff(
                params, request_id=request.request_id
            )
        if self._unified_kv_demand_enabled or (
            handoff is not None and "partial" in handoff.transfer_mode_by_layer.values()
        ):
            self._unified_kv_partial_reqs.add(request.request_id)
        # Only track if all required remote fields are present.
        remote_engine_id = params.get("remote_engine_id")
        remote_request_id = params.get("remote_request_id")
        host = params.get("remote_host")
        port = params.get("remote_port")
        tp_size = params.get("tp_size")
        if (
            remote_engine_id is None
            or remote_request_id is None
            or host is None
            or port is None
            or tp_size is None
        ):
            return
        if remote_engine_id not in self._heartbeat_by_engine:
            self._heartbeat_by_engine[remote_engine_id] = HeartbeatInfo(
                req_ids=set(),
                host=host,
                port=port,
                tp_size=tp_size,
            )
        self._heartbeat_by_engine[remote_engine_id].req_ids.add(remote_request_id)
        self._heartbeat_req_engine[request.request_id] = (
            remote_engine_id,
            remote_request_id,
        )

    def _stop_heartbeat(self, req_id: ReqId) -> None:
        """Remove *req_id* from heartbeat tracking (if tracked)."""
        if key := self._heartbeat_req_engine.pop(req_id, None):
            engine_id, remote_id = key
            if info := self._heartbeat_by_engine.get(engine_id):
                info.req_ids.discard(remote_id)
                if not info.req_ids:
                    # Clean up empty engines so we don't leak a key when remote dies.
                    del self._heartbeat_by_engine[engine_id]

    def get_sw_clipped_blocks(self, block_ids: BlockIds) -> BlockIds:
        """
        Clip the number of blocks to the sliding window size for each kv cache group
        that employs SWA.
        This is necessary because the KV Cache manager initially allocates blocks for
        the entire sequence length, and successively cleans up blocks that are outside
        the window prior to the `request_finished_all_groups` hook.
        """
        if len(block_ids) == 0 or not self._is_hma_required:
            # No blocks to clip eg Full prefix cache hit or not a hybrid model.
            return block_ids
        # NOTE (NickLucche) This logic is currently handled at the connector level
        # because offloading connectors might want to receive the whole sequence even
        # for SWA groups. We will abstract this logic once the interface is more stable
        assert len(block_ids) == len(self.blocks_per_sw), (
            "Number of KV cache groups must match"
        )
        # For non-SWA groups, blocks_per_sw is 0 so we return all block_ids unchanged
        return tuple(
            [
                blocks[-self.blocks_per_sw[i] :]
                if self.blocks_per_sw[i] > 0
                else blocks
                for i, blocks in enumerate(block_ids)
            ]
        )

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.
        """
        self.set_xfer_handshake_metadata_pp_aware(
            {(0, tp_rank): rank_metadata for tp_rank, rank_metadata in metadata.items()}
        )

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """Serve every worker's handshake metadata, keyed by (pp_rank, tp_rank).

        Args:
            metadata (dict): the handshake metadata to set.
        """
        encoded_data: dict[tuple[int, int], bytes] = {}
        encoder = msgspec.msgpack.Encoder()
        for (pp_rank, tp_rank), rank_metadata in metadata.items():
            if not isinstance(rank_metadata, NixlHandshakePayload):
                raise ValueError(
                    "NixlConnectorScheduler expects NixlHandshakePayload for "
                    "handshake metadata."
                )
            encoded_data[(pp_rank, tp_rank)] = encoder.encode(rank_metadata)
            logger.debug(
                "PP rank %d, TP rank %d: encoded NixlHandshakePayload size: %s bytes",
                pp_rank,
                tp_rank,
                str(len(encoded_data[(pp_rank, tp_rank)])),
            )

        # Only start the listener when we have metadata to serve.
        if self._nixl_handshake_listener_t is None:
            ready_event = threading.Event()
            self._nixl_handshake_listener_t = threading.Thread(
                target=self._nixl_handshake_listener,
                args=(
                    encoded_data,
                    ready_event,
                    self._stop_event,
                    self.side_channel_host,
                    self.side_channel_port,
                ),
                daemon=True,
                name="nixl_handshake_listener",
            )
            self._nixl_handshake_listener_t.start()
            ready_event.wait()  # Wait for listener ZMQ socket to be ready.

    @staticmethod
    def _nixl_handshake_listener(
        encoded_data: dict[tuple[int, int], Any],
        ready_event: threading.Event,
        stop_event: threading.Event,
        host: str,
        port: int,
    ):
        """Background thread for getting new NIXL handshakes."""
        # NOTE(rob): this is a simple implementation. We will move
        # to a better approach via HTTP endpoint soon.

        # Listen for new requests for metadata.
        path = make_zmq_path("tcp", host, port)
        logger.debug("Starting listening on path: %s", path)
        with zmq_ctx(zmq.ROUTER, path) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 1000)
            ready_event.set()
            while True:
                try:
                    identity, _, msg = sock.recv_multipart()
                except zmq.Again:
                    if stop_event.is_set():
                        break
                    continue
                # (GET_META_MSG, tp_rank) or (GET_META_MSG, pp_rank, tp_rank);
                # the two-field form comes from a single-stage peer.
                msg, *ranks = msgspec.msgpack.decode(msg)
                target = (0, ranks[0]) if len(ranks) == 1 else tuple(ranks)
                logger.debug("Received message for (pp, tp) rank %s", target)
                if msg != GET_META_MSG:
                    logger.warning("Connection listener got unexpected message %s", msg)
                # An empty reply tells the peer this engine has no such
                # worker (a pipeline layout mismatch) instead of hanging it.
                sock.send_multipart((identity, b"", encoded_data.get(target, b"")))

    def _mamba_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1)."""
        if self._has_mamba and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            # Guard against repeated truncation after preemption/reschedule.
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            params["_p_side_truncated"] = True

    def _build_save_meta(
        self,
        meta: NixlConnectorMetadata,
        scheduler_output: SchedulerOutput,
    ) -> None:
        # only called when use_host_buffer is True to build the save metadata

        # NOTE: For the prefill side, there might be a chance that an early added
        # request is a chunked prefill, so we need to check if new blocks are added
        for req_id, new_block_id_groups, _ in yield_req_data(scheduler_output):
            req_to_save = self._reqs_need_save.get(req_id)
            if req_to_save is None or new_block_id_groups is None:
                continue
            req = req_to_save

            assert req.kv_transfer_params is not None
            clipped_block_id_groups = self.get_sw_clipped_blocks(new_block_id_groups)
            meta.add_new_req_to_save(
                request_id=req_id,
                local_block_ids=clipped_block_id_groups,
                kv_transfer_params=req.kv_transfer_params,
            )
            assert scheduler_output.num_scheduled_tokens is not None
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            is_partial = (
                req.num_computed_tokens + num_scheduled_tokens
            ) < req.num_prompt_tokens
            if not is_partial:
                # For non-partial prefills, once new req_meta is scheduled, it
                # can be removed from _reqs_need_save.
                # For partial prefill case, we will retain the request in
                # _reqs_need_save until all blocks are scheduled with req_meta.
                # Therefore, only pop if `not is_partial`.
                self._reqs_need_save.pop(req_id)

    def allocate_prefill_request_id(self, request_id: ReqId) -> int:
        """Assign this producer request its 64-bit peer-fetch id (§5.1).

        The counter is monotonic and never reused, so a consumer holding a
        retired id cannot be mistaken for one holding a live id: the producer's
        request table simply no longer contains it, and the copy engine faults
        rather than reading whatever now occupies those blocks.
        """
        existing = self._prefill_request_ids.get(request_id)
        if existing is not None:
            return existing
        assigned = self._next_prefill_request_id
        self._next_prefill_request_id += 1
        self._prefill_request_ids[request_id] = assigned
        record_dir = os.environ.get("UNIFIED_KV_PF_INSTALL_RECORD_DIR")
        if record_dir:
            # Debug only: joins the consumer's recorded request ids to the
            # rows the copy engine installs under this id.
            os.makedirs(record_dir, exist_ok=True)
            with open(
                os.path.join(record_dir, "prefill_request_ids.jsonl"),
                "a",
                encoding="utf-8",
            ) as out:
                record = {"request_id": request_id, "prefill_request_id": assigned}
                out.write(json.dumps(record) + "\n")
        return assigned

    def record_peer_fetch_page_table(
        self, request_id: ReqId, prefill_request_id: int, block_ids: BlockIds
    ) -> None:
        """Queue this request's logical-to-physical rows for the copy engine.

        Only the producer knows this mapping and only its engine needs it, so it
        travels worker-ward rather than over the wire. The rows are indexed by
        logical page, which is exactly what a consumer request names.
        """
        if not self._unified_kv_peer_fetch_enabled or prefill_request_id <= 0:
            import logging

            logging.getLogger(__name__).warning(
                "UKV install SKIPPED: peer_fetch_enabled=%s prefill_request_id=%s",
                self._unified_kv_peer_fetch_enabled,
                prefill_request_id,
            )
            return
        rows = tuple(tuple(int(block) for block in group) for group in block_ids)
        if not rows or not rows[0]:
            return
        self._pending_peer_fetch_installs[prefill_request_id] = rows
        self._peer_fetch_ids_by_request[request_id] = prefill_request_id

    def hold_peer_fetch_binding(self, request_id: ReqId) -> None:
        """Withhold the request's owner binding until its handoff export ends.

        The hold drains together with the request's page-table install, so
        every producer worker has it before the consumer can name the id.
        """
        prefill_request_id = self._peer_fetch_ids_by_request.get(request_id)
        if prefill_request_id is None:
            return
        if self.early_peer_fetch_install_mode == "1":
            early = self._early_peer_fetch_installs.get(request_id)
            if early is not None and early.export_held:
                return
        self._pending_peer_fetch_export_holds[prefill_request_id] = request_id

    def pop_pending_peer_fetch_installs(
        self,
    ) -> tuple[dict[int, BlockIds], tuple[int, ...], dict[int, ReqId]] | None:
        """Drain installs queued since the last drain, for an eager flush.

        Lets the caller push a request's page-table rows (and export holds)
        to the producer workers before the request's ``prefill_request_id``
        can reach a consumer, rather than waiting for the next
        ``build_connector_meta``. With early installs only rows and holds the
        final-chunk step did not carry need that; removals wait for it.
        """
        urgent = bool(
            self._pending_peer_fetch_installs or self._pending_peer_fetch_export_holds
        )
        if self.early_peer_fetch_install_mode == "1":
            if not urgent:
                return None
            EARLY_INSTALL_STATS.fallback_flushes += 1
        elif not (urgent or self._pending_peer_fetch_removals):
            return None
        installs = self._pending_peer_fetch_installs
        removals = tuple(self._pending_peer_fetch_removals)
        holds = self._pending_peer_fetch_export_holds
        self._pending_peer_fetch_installs = {}
        self._pending_peer_fetch_removals = set()
        self._pending_peer_fetch_export_holds = {}
        return installs, removals, holds

    def retire_prefill_request_id(self, request_id: ReqId) -> int | None:
        """Drop a finished producer request's id. Returns it if it was live.

        Retiring the id is what makes stale consumer requests fail loudly, so
        the engine's table must be told as well; an id left installed would let
        a late request read blocks that have since been reallocated.
        """
        retired = self._prefill_request_ids.pop(request_id, None)
        installed = self._peer_fetch_ids_by_request.pop(request_id, None)
        if self.early_peer_fetch_install_mode != "0":
            self._early_peer_fetch_installs.pop(request_id, None)
            if installed is not None:
                # The removal forgets the worker's hold as well.
                self._pending_peer_fetch_export_hold_cancels.discard(installed)
        # An install that never reached the worker is cancelled in place rather
        # than queued and immediately removed.
        if installed is not None:
            self._pending_peer_fetch_export_holds.pop(installed, None)
            if self._pending_peer_fetch_installs.pop(installed, None) is None:
                self._pending_peer_fetch_removals.add(installed)
        return retired

    def queue_early_peer_fetch_install(
        self,
        request_id: ReqId,
        block_ids: BlockIds,
        *,
        export_expected: bool,
    ) -> None:
        """Send a request's rows with the step that runs its final prefill chunk.

        Its ``prefill_request_id`` is assigned now but reaches a consumer only
        with the handoff, after this step's output: by then every producer
        worker has applied this step's metadata, so the handoff needs no
        blocking flush. ``export_expected`` also holds the owner binding for
        the export the handoff is predicted to queue.
        """
        if self.early_peer_fetch_install_mode == "0":
            return
        if request_id in self._early_peer_fetch_installs:
            # The final chunk runs again (its first run was rolled back), and
            # may land in other blocks.
            self.discard_early_peer_fetch_install(request_id)
        rows = as_rows(block_ids)
        if not self._unified_kv_peer_fetch_enabled or not rows or not rows[0]:
            return
        prefill_request_id = self.allocate_prefill_request_id(request_id)
        self.record_peer_fetch_page_table(request_id, prefill_request_id, block_ids)
        if export_expected:
            self._pending_peer_fetch_export_holds[prefill_request_id] = request_id
        self._early_peer_fetch_installs[request_id] = EarlyInstall(
            prefill_request_id, rows, export_expected
        )
        EARLY_INSTALL_STATS.queued += 1

    def record_handoff_peer_fetch_page_table(
        self, request_id: ReqId, prefill_request_id: int, block_ids: BlockIds
    ) -> None:
        """Queue the handoff's rows unless the final-chunk step already sent them.

        Rows that differ where the copy engine reads them are queued again,
        so the blocking flush installs them before the id leaves the engine.
        """
        early = (
            self._early_peer_fetch_installs.get(request_id)
            if self.early_peer_fetch_install_mode != "0"
            else None
        )
        if early is None:
            self.record_peer_fetch_page_table(request_id, prefill_request_id, block_ids)
            return
        assert early.prefill_request_id == prefill_request_id
        rows = as_rows(block_ids)
        geometry = _producer_layer_geometry(self)
        fetch_groups = {
            geometry.group_id_by_layer[layer] for layer in geometry.partial_layers
        }
        outcome = compare_early_rows(early.rows, rows, fetch_groups)
        EARLY_INSTALL_STATS.record_handoff(outcome)
        if outcome == "mismatch":
            logger.warning(
                "UKV early peer-fetch rows of request %s (%d) differ at its "
                "handoff: %d vs %d groups, differing groups %s (fetch groups "
                "%s); installing the handoff rows before it leaves the engine.",
                request_id,
                prefill_request_id,
                len(early.rows),
                len(rows),
                [
                    group_id
                    for group_id, (sent, kept) in enumerate(zip(early.rows, rows))
                    if sent != kept
                ],
                sorted(fetch_groups),
            )
        if outcome == "mismatch" or self.early_peer_fetch_install_mode == "shadow":
            self.record_peer_fetch_page_table(request_id, prefill_request_id, block_ids)

    def settle_early_peer_fetch_install(
        self, request_id: ReqId, export_queued: bool
    ) -> None:
        """Reconcile the early export hold with the handoff's decision.

        A hold without an export would withhold the owner binding until the
        gate times out, so it is cancelled with the next step's metadata. An
        export without an early hold was already held by
        :meth:`hold_peer_fetch_binding`, which the blocking flush delivers.
        """
        if self.early_peer_fetch_install_mode == "0":
            return
        early = self._early_peer_fetch_installs.pop(request_id, None)
        if early is None:
            return
        if early.export_held and not export_queued:
            EARLY_INSTALL_STATS.export_held_unused += 1
            self._pending_peer_fetch_export_hold_cancels.add(early.prefill_request_id)
        elif export_queued and not early.export_held:
            EARLY_INSTALL_STATS.export_unpredicted += 1

    def discard_early_peer_fetch_install(self, request_id: ReqId) -> None:
        """Retire an early install whose request will not hand off as sent."""
        if self.early_peer_fetch_install_mode == "0":
            return
        if request_id not in self._early_peer_fetch_installs:
            return
        EARLY_INSTALL_STATS.discarded += 1
        self.retire_prefill_request_id(request_id)

    def _build_unified_kv_producer_handoff(
        self,
        request: "Request",
        block_ids: BlockIds,
    ):
        from vllm.v1.kv_cache_interface import (
            SlidingWindowSpec,
            UniformTypeKVCacheSpecs,
        )
        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.handoff import build_unified_kv_request_handoff

        config = get_unified_kv_config()
        if not config.enabled or config.role != "producer":
            return None
        if len(block_ids) < len(self.kv_cache_config.kv_cache_groups):
            raise ValueError("KV block IDs do not cover every cache group.")
        geometry = _producer_layer_geometry(self)
        partial_layers = geometry.partial_layers
        candidates = self._unified_kv_warm_candidates.pop(request.request_id, {})
        if is_unified_kv_import(request.kv_transfer_params):
            warm_pages_by_layer = imported_warm_pages(
                request.kv_transfer_params, geometry, request.num_prompt_tokens
            )
            logger.info(
                "UKV import handoff: request=%s prompt=%d warm_pages=%d",
                request.request_id,
                request.num_prompt_tokens,
                sum(pages.size for pages in warm_pages_by_layer.values()),
            )
        else:
            warm_pages_by_layer = _finalize_producer_warm_pages(
                self, request, candidates
            )
        handoff = build_unified_kv_request_handoff(
            request_id=request.request_id,
            candidates={},
            layer_policies=geometry.policies,
            logical_page_count_by_layer=geometry.logical_page_count_by_layer(
                request.num_prompt_tokens
            ),
            storage_page_size_by_layer=geometry.storage_page_size_by_layer,
            remote_owner_by_layer={
                layer_name: self.engine_id for layer_name in partial_layers
            },
            request_generation=request.request_generation,
            handoff_epoch=request.request_generation,
            partial_warm_pages={
                layer_name: pages.tolist()
                for layer_name, pages in warm_pages_by_layer.items()
            },
        )
        # Full-transfer bounded-window caches need only the live suffix. The
        # ordinary NIXL path applies the same rule in get_sw_clipped_blocks();
        # Unified KV must preserve logical page IDs for per-layer transfer, so
        # express the clipping in the handoff instead of slicing block lists.
        for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):
            group_spec = group.kv_cache_spec
            layer_specs = (
                group_spec.kv_cache_specs
                if isinstance(group_spec, UniformTypeKVCacheSpecs)
                else dict.fromkeys(group.layer_names, group_spec)
            )
            if not all(
                isinstance(spec, SlidingWindowSpec) for spec in layer_specs.values()
            ):
                continue
            retained_pages = self.blocks_per_sw[group_id]
            for layer_name in group.layer_names:
                logical_pages = handoff.logical_page_count_by_layer[layer_name]
                first_page = max(0, logical_pages - retained_pages)
                handoff.warm_pages_by_layer[layer_name] = list(
                    range(first_page, logical_pages)
                )
                handoff.transfer_mode_by_layer[layer_name] = "window"
        return handoff

    def prepare_unified_kv_producer_handoff(self, request: "Request"):
        """Build and cache a producer request's handoff before row permutation.

        Warm page selection depends only on ``num_prompt_tokens`` and the
        collected top-k candidates (never physical block ids), so building it
        ahead of ``permute_unified_kv_pages`` lets a handoff store export pin
        the pre-permutation homogeneous bundle while ``request_finished``
        reuses the same handoff with post-permutation ``remote_block_ids``.
        """
        params = getattr(request, "kv_transfer_params", None)
        if not (params and params.get("do_remote_decode")):
            return None
        prepared = getattr(self, "_prepared_producer_handoffs", None)
        if prepared is None:
            prepared = self._prepared_producer_handoffs = {}
        existing = prepared.get(request.request_id)
        if existing is not None:
            return existing
        dummy_groups = ((),) * len(self.kv_cache_config.kv_cache_groups)
        handoff = self._build_unified_kv_producer_handoff(request, dummy_groups)
        if handoff is not None:
            prepared[request.request_id] = handoff
        return handoff

    @property
    def unified_kv_c4a_permute_enabled(self) -> bool:
        return self._c4a_permute_enabled

    def queue_unified_kv_c4a_permute(
        self,
        request_id: ReqId,
        *,
        num_prompt_tokens: int,
        first_private_page: int,
        num_pages: int,
        block_ids: tuple[int, ...],
        defer_swap: bool = False,
    ) -> "C4APermuteSpec | None":
        """Have this step's workers regroup one request's private C4A pages.

        Must be called in the step that schedules the request's final prefill
        chunk: the workers act on the spec right after that forward (or prepare
        offsets and wait for ``commit_unified_kv_c4a_permute`` when
        ``defer_swap=True`` so handoff export stages pre-swap bytes first).
        """
        if not self._c4a_permute_enabled:
            return None
        from vllm.v1.unified_kv.c4a_permutation import C4APermuteSpec

        early = (
            self._early_peer_fetch_installs.get(request_id)
            if self.early_peer_fetch_install_mode != "0"
            else None
        )
        spec = C4APermuteSpec(
            request_id=request_id,
            epoch=self._next_c4a_permute_epoch,
            num_prompt_tokens=num_prompt_tokens,
            first_private_page=first_private_page,
            num_pages=num_pages,
            block_ids=tuple(block_ids),
            prefill_request_id=early.prefill_request_id if early is not None else 0,
            defer_swap=defer_swap,
        )
        self._next_c4a_permute_epoch += 1
        self._c4a_permute_specs[request_id] = spec
        self._c4a_permute_unsent[request_id] = spec
        self._c4a_permute_digests.pop(request_id, None)
        self._c4a_permute_conflicts.discard(request_id)
        verified = getattr(self, "_verified_c4a_epochs", None)
        if verified is not None:
            verified.pop(request_id, None)
        return spec

    def discard_unified_kv_c4a_permute(
        self, request_id: ReqId, *, record_worker_discard: bool = True
    ) -> "C4APermuteSpec | None":
        """Forget a pending spec; return it so the caller can drop stale keys.

        The workers may already have moved the bytes (or stashed a deferred
        swap), so a request that does not publish its layout drops its blocks'
        prefix-cache keys and tells workers to discard any deferred swap.
        """
        unsent = self._c4a_permute_unsent.pop(request_id, None)
        self._c4a_permute_digests.pop(request_id, None)
        self._c4a_permute_conflicts.discard(request_id)
        verified = getattr(self, "_verified_c4a_epochs", None)
        if verified is not None:
            verified.pop(request_id, None)
        prepared = getattr(self, "_prepared_producer_handoffs", None)
        if prepared is not None:
            prepared.pop(request_id, None)
        spec = self._c4a_permute_specs.pop(request_id, None)
        if (
            record_worker_discard
            and spec is not None
            and spec.defer_swap
            and unsent is None
        ):
            discards = getattr(self, "_pending_c4a_discards", None)
            if discards is None:
                discards = self._pending_c4a_discards = []
            discards.append((request_id, spec.epoch))
        return spec

    def commit_unified_kv_c4a_permute(
        self,
        request_id: ReqId,
        *,
        has_swaps: bool = True,
        cow_copies: tuple[tuple[int, int], ...] = (),
        new_block_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Queue worker execution of a verified deferred C4A slot swap."""
        verified = getattr(self, "_verified_c4a_epochs", None)
        if verified is None:
            return
        epoch = verified.pop(request_id, None)
        if epoch is None:
            return
        pfid = self.allocate_prefill_request_id(request_id)
        prepared = getattr(self, "_prepared_producer_handoffs", None)
        if prepared is not None and has_swaps:
            handoff = prepared.get(request_id)
            if handoff is not None and hasattr(handoff, "c4a_swap_pending"):
                handoff.c4a_swap_pending = True
        commits = getattr(self, "_pending_c4a_commits", None)
        if commits is None:
            commits = self._pending_c4a_commits = []
        if cow_copies or new_block_ids is not None:
            commits.append((request_id, epoch, pfid, cow_copies, new_block_ids))
        else:
            commits.append((request_id, epoch, pfid))

    def pop_pending_c4a_permute_actions(
        self,
    ) -> tuple[tuple[Any, ...], tuple[tuple[ReqId, int], ...]] | None:
        commits = getattr(self, "_pending_c4a_commits", None)
        discards = getattr(self, "_pending_c4a_discards", None)
        if not commits and not discards:
            return None
        out_commits = tuple(commits) if commits else ()
        out_discards = tuple(discards) if discards else ()
        if commits:
            commits.clear()
        if discards:
            discards.clear()
        return out_commits, out_discards

    def plan_unified_kv_producer_layout(
        self, request: "Request"
    ) -> "C4APermutationPlan | None":
        """Return the plan every worker applied, or None if none was sent.

        Reads but does not consume the warm candidates, which the handoff
        needs next.

        Raises:
            C4APermutationMismatch: If a rank's digest is missing, conflicting
                or different from the plan derived here.
        """
        from vllm.v1.unified_kv.c4a_permutation import (
            C4APermutationMismatch,
            plan_c4a_permutation,
        )

        request_id = request.request_id
        conflicted = request_id in self._c4a_permute_conflicts
        digests = self._c4a_permute_digests.get(request_id, {})
        spec = self.discard_unified_kv_c4a_permute(
            request_id, record_worker_discard=False
        )
        if spec is None:
            return None
        try:
            if conflicted:
                raise C4APermutationMismatch("a rank reported two digests", spec)
            try:
                warm_pages_by_layer = _finalize_producer_warm_pages(
                    self, request, self._unified_kv_warm_candidates.get(request_id, {})
                )
                plan = plan_c4a_permutation(
                    warm_pages_by_layer, spec.num_pages, spec.first_private_page
                )
            except (RuntimeError, ValueError, KeyError) as exc:
                raise C4APermutationMismatch(str(exc), spec) from exc
            parallel = self.vllm_config.parallel_config
            tp_size = parallel.tensor_parallel_size
            world_size = parallel.pipeline_parallel_size * tp_size
            if set(digests) != set(range(world_size)):
                raise C4APermutationMismatch(
                    f"digests from ranks {sorted(digests)} of {world_size}", spec
                )
            # Each stage regroups only its own layers; together they cover all.
            layer_pp_ranks = self.kv_cache_config.layer_pp_ranks
            stage_layers: dict[int, list[str]] = {}
            for layer_name in plan.warm_pages_by_layer:
                stage_layers.setdefault(layer_pp_ranks.get(layer_name, 0), []).append(
                    layer_name
                )
            if not set(stage_layers) <= set(range(parallel.pipeline_parallel_size)):
                raise C4APermutationMismatch(
                    f"C4A layers on stages {sorted(stage_layers)}", spec
                )
            expected = {
                stage: plan.digest(spec.block_ids, stage_layers.get(stage, ()))
                for stage in range(parallel.pipeline_parallel_size)
            }
            differing = sorted(
                rank
                for rank, value in digests.items()
                if value != expected[rank // tp_size]
            )
            if differing:
                raise C4APermutationMismatch(
                    f"ranks {differing} applied a different layout", spec
                )
        except C4APermutationMismatch:
            if spec.defer_swap:
                discards = getattr(self, "_pending_c4a_discards", None)
                if discards is None:
                    discards = self._pending_c4a_discards = []
                discards.append((request_id, spec.epoch))
            raise
        if spec.prefill_request_id > 0:
            self._permute_early_peer_fetch_rows(request_id, spec, plan)
        if spec.defer_swap:
            verified = getattr(self, "_verified_c4a_epochs", None)
            if verified is None:
                verified = self._verified_c4a_epochs = {}
            verified[request_id] = spec.epoch
        return plan

    def _permute_early_peer_fetch_rows(
        self, request_id: ReqId, spec: "C4APermuteSpec", plan: "C4APermutationPlan"
    ) -> None:
        """Mirror the workers' regrouping of a request's early-installed rows."""
        early = self._early_peer_fetch_installs.get(request_id)
        if early is None or early.prefill_request_id != spec.prefill_request_id:
            return
        swaps = plan.swaps_by_group(_producer_layer_geometry(self).group_id_by_layer)
        self._early_peer_fetch_installs[request_id] = replace(
            early, rows=permute_rows(early.rows, swaps)
        )

    def _take_unified_kv_c4a_digests(self, reports) -> set[ReqId]:
        """Record per-rank digests; return requests whose report is stale."""
        stale: set[ReqId] = set()
        if not reports:
            return stale
        for request_id, epoch, rank, digest in reports:
            spec = self._c4a_permute_specs.get(request_id)
            if spec is None or spec.epoch != epoch:
                stale.add(request_id)
                continue
            ranks = self._c4a_permute_digests.setdefault(request_id, {})
            if ranks.setdefault(rank, digest) != digest:
                self._c4a_permute_conflicts.add(request_id)
        return stale

    def queue_unified_kv_admission_commands(self, metadata: object | None) -> None:
        """Queue validated scheduler commands for the next worker step."""
        from vllm.v1.unified_kv.admission import (
            UnifiedKVAdmissionCommandMetadata,
        )

        if metadata is None:
            return
        if not isinstance(metadata, UnifiedKVAdmissionCommandMetadata):
            raise TypeError(
                "Unified KV admission commands must use the command metadata type."
            )
        for command in metadata.commands:
            if (
                command.victim_logical_page_id is not None
                and command.replacement_phase == "prepare"
            ):
                raise ValueError("Victim admission commands are not supported.")
            identity = command.identity
            existing = self._pending_unified_kv_admission_commands.get(identity)
            if existing is not None and existing != command:
                raise ValueError(f"Conflicting admission command for {identity!r}.")
            self._pending_unified_kv_admission_commands[identity] = command

    def record_published_c4a_bundle_frames(
        self,
        request_id: ReqId,
        bundle_frames: tuple[int, ...],
        first_private_page: int,
    ) -> None:
        """Stash pre-swap C4A bundle frames for standalone producer handoff."""
        store = getattr(self, "_published_c4a_bundle_frames", None)
        if store is None:
            store = self._published_c4a_bundle_frames = {}
        store[request_id] = (
            tuple(int(b) for b in bundle_frames),
            int(first_private_page),
        )

    def _add_recv_req_to_meta(
        self,
        meta: NixlConnectorMetadata,
        req_id: ReqId,
        req: "Request",
        block_ids: BlockIds,
    ) -> None:
        assert req.kv_transfer_params is not None
        params = req.kv_transfer_params
        static_warm_transfers: tuple[StaticWarmTransferSpec, ...] = ()
        initial_remote_block_ids = None
        is_import = is_unified_kv_import(params)
        handoff = get_unified_kv_request_handoff(
            params,
            request_id=req_id,
        )
        remote_block_ids = params.get("remote_block_ids")
        if (
            is_import
            and remote_block_ids
            and any(len(group) > 0 for group in block_ids)
        ):
            new_local = [list(g) for g in block_ids]
            # Strip any trailing speculative-decoding lookahead block beyond
            # num_prompt_tokens on the source producer BEFORE SWA tail-clipping
            # so _apply_prefix_caching never shifts prompt block indices.
            new_remote: list[list[int]] = []
            for g_idx, (kv_group, rem_g) in enumerate(
                zip(self.kv_cache_config.kv_cache_groups, remote_block_ids, strict=True)
            ):
                g_bs = kv_group.kv_cache_spec.block_size
                prompt_blocks = cdiv(req.num_prompt_tokens, g_bs)
                clipped_rem = list(rem_g[:prompt_blocks])
                sw = self.blocks_per_sw[g_idx] if g_idx < len(self.blocks_per_sw) else 0
                if sw > 0:
                    clipped_rem = clipped_rem[-sw:]
                new_remote.append(clipped_rem)
            bundle_info = imported_c4a_bundle_frames(params)
            if bundle_info is not None:
                bundle_frames, _ = bundle_info
                geometry = _producer_layer_geometry(self)
                c4a_groups = sorted(
                    {
                        geometry.group_id_by_layer[name]
                        for name in geometry.partial_layers
                    }
                )
                if c4a_groups:
                    rep_group = c4a_groups[0]
                    if len(new_local[rep_group]) != len(bundle_frames):
                        raise ValueError(
                            f"Imported C4A bundle frame count {len(bundle_frames)} "
                            f"does not match local count {len(new_local[rep_group])}."
                        )
                    new_remote[rep_group] = list(bundle_frames)
                    for g in c4a_groups[1:]:
                        new_local[g] = []
                        new_remote[g] = []
            block_ids = tuple(tuple(g) for g in new_local)
            initial_remote_block_ids = tuple(tuple(g) for g in new_remote)
        elif (
            handoff is not None
            and remote_block_ids
            and any(len(group) > 0 for group in block_ids)
        ):
            warm_local_block_ids: list[list[int]] = []
            for group, local_ids in zip(
                self.kv_cache_config.kv_cache_groups,
                block_ids,
                strict=True,
            ):
                representative = group.layer_names[0]
                warm_pages = handoff.warm_pages_by_layer[representative]
                if warm_pages and (
                    warm_pages[-1] >= len(local_ids)
                    or max(warm_pages) >= len(local_ids)
                ):
                    raise ValueError(
                        f"Local block table for {representative!r} does not "
                        "cover every handoff warm page."
                    )
                if (
                    len(warm_pages) == len(local_ids)
                    and handoff.transfer_mode_by_layer.get(representative) == "full"
                ):
                    warm_local_block_ids.append(list(local_ids))
                else:
                    warm_local_block_ids.append(
                        [local_ids[page_id] for page_id in warm_pages]
                    )
            plan = build_static_warm_group_transfer_plan(
                handoff=handoff,
                kv_cache_config=self.kv_cache_config,
                local_block_ids=warm_local_block_ids,
                remote_block_ids=remote_block_ids,
            )
            block_ids = plan.local_block_ids
            initial_remote_block_ids = plan.remote_block_ids
            static_warm_transfers = plan.transfers
        meta.add_new_req_to_recv(
            request_id=req_id,
            local_block_ids=block_ids,
            kv_transfer_params=params,
            static_warm_transfers=static_warm_transfers,
            initial_remote_block_ids=initial_remote_block_ids,
        )
        req_meta = meta.reqs_to_recv[req_id]
        req_meta.local_request_generation = req.request_generation
        req_meta.is_import = is_import

    def pop_pending_oob_import_reads(self) -> NixlConnectorMetadata | None:
        """Drain queued ``ukv_import`` receives into an OOB metadata packet."""
        if not self._reqs_need_recv:
            return None
        import_ids = [
            req_id
            for req_id, (req, _) in self._reqs_need_recv.items()
            if is_unified_kv_import(req.kv_transfer_params)
        ]
        if not import_ids:
            return None
        oob_meta = NixlConnectorMetadata()
        in_batch: set[ReqId] = set()
        for req_id in import_ids:
            req, block_ids = self._reqs_need_recv.pop(req_id)
            self._add_recv_req_to_meta(oob_meta, req_id, req, block_ids)
            if req_id in self._reqs_in_batch:
                self._reqs_in_batch.discard(req_id)
                in_batch.add(req_id)
        oob_meta.reqs_in_batch = in_batch
        return oob_meta

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        from vllm.v1.unified_kv import ctrl_channel

        meta = NixlConnectorMetadata()
        archive = getattr(self, "_archive", None)
        if archive is not None:
            meta.unified_kv_archive_commands = archive.take_commands()
        if getattr(self, "_c4a_permute_unsent", None):
            meta.unified_kv_c4a_permutes = self._c4a_permute_unsent
            self._c4a_permute_unsent = {}
        if self._pending_unified_kv_admission_commands:
            from vllm.v1.unified_kv.admission import (
                UnifiedKVAdmissionCommandMetadata,
            )

            meta.unified_kv_admission_commands = UnifiedKVAdmissionCommandMetadata(
                commands=tuple(self._pending_unified_kv_admission_commands.values())
            )
            self._pending_unified_kv_admission_commands.clear()

        oob_enabled = ctrl_channel.cmd_channel_enabled()
        for req_id, (req, block_ids) in list(self._reqs_need_recv.items()):
            if oob_enabled and is_unified_kv_import(req.kv_transfer_params):
                # Left in _reqs_need_recv so pop_pending_oob_import_reads()
                # broadcasts it over _ukv_cmd immediately after build_connector_meta.
                continue
            self._add_recv_req_to_meta(meta, req_id, req, block_ids)
            del self._reqs_need_recv[req_id]

        if self.use_host_buffer:
            self._build_save_meta(meta, scheduler_output)

        meta.reqs_to_send = self._reqs_need_send
        meta.reqs_in_batch = self._reqs_in_batch
        # Unified-KV requests still bound to a peer-fetch id must not have
        # their producer-side KV reclaimed by the NIXL lease: the consumer
        # fetches pages on demand for the whole decode, and the terminal
        # notification — not the lease — ends the transfer. (getattr: unit
        # tests drive build_connector_meta on partially-initialized objects.)
        prefill_request_ids = getattr(self, "_prefill_request_ids", None)
        if prefill_request_ids:
            meta.unified_kv_lease_exempt = tuple(prefill_request_ids)
        meta.reqs_not_processed = self._reqs_not_processed
        if (
            self._pending_peer_fetch_installs
            or self._pending_peer_fetch_removals
            or self._pending_peer_fetch_export_holds
        ):
            meta.unified_kv_peer_fetch_installs = self._pending_peer_fetch_installs
            meta.unified_kv_peer_fetch_removals = tuple(
                self._pending_peer_fetch_removals
            )
            meta.unified_kv_peer_fetch_export_holds = (
                self._pending_peer_fetch_export_holds
            )
            self._pending_peer_fetch_installs = {}
            self._pending_peer_fetch_removals = set()
            self._pending_peer_fetch_export_holds = {}
        if (
            self.early_peer_fetch_install_mode != "0"
            and self._pending_peer_fetch_export_hold_cancels
        ):
            meta.unified_kv_peer_fetch_export_hold_cancels = tuple(
                self._pending_peer_fetch_export_hold_cancels
            )
            self._pending_peer_fetch_export_hold_cancels = set()

        # Package heartbeats, throttled by heartbeat_interval.
        if self._heartbeat_by_engine:
            now = time.perf_counter()
            if now - self._last_heartbeat_time >= self._heartbeat_interval:
                self._last_heartbeat_time = now
                meta.heartbeat_by_engine = self._heartbeat_by_engine

        # Clear the list once workers start the transfers (preserving any
        # OOB-deferred ukv_import requests awaiting pop_pending_oob_import_reads).
        remaining_oob = set(self._reqs_need_recv.keys())
        self._reqs_in_batch = self._reqs_in_batch & remaining_oob
        self._reqs_not_processed = set()
        self._reqs_need_send = {}

        return meta

    def pop_pending_oob_send_leases(
        self,
    ) -> tuple[dict[ReqId, float], tuple[ReqId, ...]]:
        """Drain newly queued producer send leases for mid-step OOB installs."""
        sends = dict(self._reqs_need_send)
        self._reqs_need_send = {}
        prefill_request_ids = getattr(self, "_prefill_request_ids", None)
        exempt = tuple(prefill_request_ids) if prefill_request_ids else ()
        return sends, exempt

    def update_connector_worker_meta(self, worker_meta: object | None) -> None:
        """Consume worker metadata before finished requests are freed."""
        from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata

        if worker_meta is self._last_worker_meta:
            return
        self._last_worker_meta = worker_meta
        if type(worker_meta).__name__ == "MultiKVConnectorWorkerMetadata":
            for child_meta in getattr(worker_meta, "metadata", ()):
                if child_meta is not None:
                    self.update_connector_worker_meta(child_meta)
            return
        if not isinstance(worker_meta, UnifiedKVWarmPageWorkerMetadata):
            return
        archive = getattr(self, "_archive", None)
        if archive is not None and worker_meta.archive_events:
            archive.update_events(worker_meta.archive_events)
        if worker_meta.swapped_blocks or worker_meta.swapped_ring_overflowed:
            # Producer APC: any rank's report poisons the shared logical
            # slot, so union without waiting for full-rank coverage.
            self._pending_unified_kv_swapped_blocks.update(worker_meta.swapped_blocks)
            self._unified_kv_swapped_ring_overflowed = (
                self._unified_kv_swapped_ring_overflowed
                or worker_meta.swapped_ring_overflowed
            )
        for release in worker_meta.releases:
            # One block id spans every pipeline stage, so every (pp, tp)
            # worker must report; ranks are engine-wide worker ranks.
            expected_workers = max(
                1,
                int(getattr(release, "expected_world_size", 0))
                or int(getattr(release, "expected_tp_size", 1)),
            )
            if worker_meta.expected_workers < expected_workers:
                raise ValueError(
                    "Unified KV warm release metadata expects more workers than "
                    "the aggregated connector output."
                )
            existing = self._pending_unified_kv_warm_releases.get(release.identity)
            if existing is not None and existing != release:
                raise ValueError(
                    f"Conflicting Unified KV warm release {release.identity!r}."
                )
            if existing is not None:
                continue
            # Each worker drains its release exactly once, so ranks must be
            # accumulated across steps: different producer ranks can process
            # their paired consumer's notification on different steps, and a
            # rank set covering only the current step would drop the release.
            rank_sets = worker_meta.release_rank_sets()
            ranks = self._unified_kv_warm_release_ranks.setdefault(
                release.identity, set()
            )
            ranks.update(rank_sets.get(release.identity, ()))
            if len(ranks) < expected_workers:
                continue
            self._unified_kv_warm_release_ranks.pop(release.identity, None)
            self._pending_unified_kv_warm_releases[release.identity] = release
            if _WARM_RELEASE_TRACE:
                logger.info(
                    "UKV warm release quorum: req=%s ranks=%s expected=%d",
                    release.request_id,
                    sorted(ranks),
                    expected_workers,
                )
        # A stale digest comes from a step whose request was discarded after
        # its spec went out; its candidates are equally stale.
        stale_requests = self._take_unified_kv_c4a_digests(worker_meta.c4a_permutations)
        for request_id, candidates in worker_meta.to_candidates().items():
            if request_id in stale_requests:
                continue
            existing = self._unified_kv_warm_candidates.get(request_id)
            if existing is None:
                self._unified_kv_warm_candidates[request_id] = candidates
            else:
                for layer_name, candidate in candidates.items():
                    previous = existing.get(layer_name)
                    if previous is not None and (
                        previous.request_id != candidate.request_id
                        or previous.layer_name != candidate.layer_name
                        or previous.storage_page_size != candidate.storage_page_size
                        or previous.prompt_logical_pages
                        != candidate.prompt_logical_pages
                        or previous.compressed_topk_indices.tolist()
                        != candidate.compressed_topk_indices.tolist()
                    ):
                        raise ValueError(
                            "Conflicting Unified KV warm candidate for "
                            f"{request_id!r}/{layer_name!r}."
                        )
                    existing[layer_name] = candidate

    def take_unified_kv_warm_releases(self) -> tuple[Any, ...]:
        """Take releases that have acknowledgements from every producer rank."""
        releases = tuple(self._pending_unified_kv_warm_releases.values())
        self._pending_unified_kv_warm_releases.clear()
        return releases

    def take_unified_kv_swapped_blocks(self) -> tuple[set[tuple[int, int]], bool]:
        """Take producer-APC overwritten ``(group, block)`` slots to evict."""
        blocks = self._pending_unified_kv_swapped_blocks
        overflowed = self._unified_kv_swapped_ring_overflowed
        self._pending_unified_kv_swapped_blocks = set()
        self._unified_kv_swapped_ring_overflowed = False
        return blocks, overflowed

    def get_unified_kv_producer_handoff(self, request_id: str):
        """Return the producer-local handoff contract for one retained request."""
        return self._unified_kv_producer_handoffs.get(request_id)

    def take_unified_kv_finalized_prefixes(self) -> tuple[Any, ...]:
        """Take prefixes whose producer restore committed this step."""
        archive = getattr(self, "_archive", None)
        return archive.take_finalized() if archive is not None else ()

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Consume worker metadata and stop heartbeating completed requests."""
        self.update_connector_worker_meta(connector_output.kv_connector_worker_meta)
        for req_id in connector_output.finished_recving or ():
            if req_id not in self._unified_kv_partial_reqs:
                self._stop_heartbeat(req_id)
        # A producer request whose blocks are released must lose its peer-fetch
        # id at the same moment: the id is the only thing standing between a late
        # consumer request and blocks that now belong to someone else.
        for req_id in connector_output.finished_sending or ():
            self._unified_kv_producer_handoffs.pop(req_id, None)
            self.retire_prefill_request_id(req_id)

    def has_pending_push_work(self) -> bool:
        archive = getattr(self, "_archive", None)
        return archive is not None and archive.pending

    ############################################################
    # Abstract methods that subclasses must implement
    ############################################################

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        raise NotImplementedError

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        raise NotImplementedError

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        raise NotImplementedError
