# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific scheduler-side logic for the NIXL connector."""

import os
import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.logger import init_logger
from vllm.v1.unified_kv.handoff import (
    UNIFIED_KV_HANDOFF_PARAM,
    get_unified_kv_request_handoff,
    with_unified_kv_request_handoff,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# UNIFIED_KV_PREEMPT_TRACE=1 promotes the KV-transfer decisions that matter for
# preemption recovery to INFO: what the connector reports as externally
# available each time a request is (re-)admitted, and when the one-shot
# do_remote_prefill flag is consumed. A preempted request re-enters the waiting
# queue with num_computed_tokens reset to 0, so these two lines say whether it
# can re-obtain its KV from the producer or has to recompute locally.
_PREEMPT_TRACE = os.environ.get("UNIFIED_KV_PREEMPT_TRACE") == "1"

# kv_transfer_params a remote prefill needs besides remote_block_ids.
_REMOTE_PARAMS = ("remote_engine_id", "remote_request_id", "remote_host", "remote_port")


def _group_sizes(blocks: "KVCacheBlocks") -> tuple[int, ...]:
    return tuple(len(group) for group in blocks.blocks)


class NixlPullConnectorScheduler(NixlBaseConnectorScheduler):
    """Pull-specific scheduler logic (READ-based KV transfer)."""

    @staticmethod
    def _unified_kv_conserve_pool() -> bool:
        """Whether pool conservation owns this deployment's handoff flow."""
        from vllm.v1.unified_kv.config import get_unified_kv_config

        return get_unified_kv_config().conserve_pool

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        from vllm.v1.unified_kv.config import get_unified_kv_config

        config = get_unified_kv_config()
        self._archive = None
        if config.archive_transport_enabled:
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_scheduler import (  # noqa: E501
                NixlArchiveScheduler,
            )

            self._archive = NixlArchiveScheduler(self)
        # Advertised per request so a consumer starts restores only here.
        self._serves_apc_restore = (
            self._archive is not None
            and config.role == "producer"
            and config.apc_restore
            and config.producer_apc
            and vllm_config.cache_config.enable_prefix_caching
        )
        self._serves_store_export = self._serves_apc_restore and config.store_export

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        result = self._match_external_tokens(request, num_computed_tokens)
        if _PREEMPT_TRACE and request.num_preemptions:
            # Only preempted requests are interesting here, and only they are
            # rare enough to log per admission attempt: the waiting-queue loop
            # calls this for every candidate on every scheduler step.
            params = request.kv_transfer_params or {}
            logger.info(
                "ukv-preempt match: req=%s preemptions=%d status=%s "
                "num_computed=%d -> external=%d async=%s | "
                "do_remote_prefill=%s remote_blocks_processed=%s "
                "has_remote_block_ids=%s has_ukv_handoff=%s",
                request.request_id,
                request.num_preemptions,
                request.status,
                num_computed_tokens,
                result[0],
                result[1],
                params.get("do_remote_prefill"),
                params.get("_remote_blocks_processed"),
                bool(params.get("remote_block_ids")),
                UNIFIED_KV_HANDOFF_PARAM in params,
            )
        return result

    def _match_external_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            token_ids = request.prompt_token_ids or []
            actual = self._mamba_prefill_token_count(len(token_ids))
            count = actual - num_computed_tokens
            if count > 0:
                return count, True

        if params is not None and params.get("do_remote_decode") and self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)

        if (
            params is not None
            and params.get("do_remote_decode")
            and params.get("remote_block_ids")
            and all(
                p in params
                for p in (
                    "remote_engine_id",
                    "remote_request_id",
                    "remote_host",
                    "remote_port",
                )
            )
        ):
            # Decode node has kv blocks for part of prefill request, so, provide them
            # as an external token count to scheduler.
            # The tokens will be loaded if not already present
            # in the prefill node local cache
            remote_num_tokens = params.get("remote_num_tokens") or 0
            count = (
                min(remote_num_tokens, request.num_prompt_tokens) - num_computed_tokens
            )
            if count > 0:
                # Check kv_recompute_threshold: skip pull if
                # remote tokens are below the threshold.
                if (
                    self.kv_recompute_threshold > 0
                    and count < self.kv_recompute_threshold
                ):
                    logger.debug(
                        "Skipping remote pull for %s: %d remote tokens < threshold %d",
                        request.request_id,
                        count,
                        self.kv_recompute_threshold,
                    )
                    return 0, False
                return count, True

        # No remote prefill for this request.
        return 0, False

    def _load_block_ids(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> BlockIds:
        """The local blocks a remote prefill of ``request`` is read into."""
        handoff = get_unified_kv_request_handoff(
            request.kv_transfer_params,
            request_id=request.request_id,
        )
        if handoff is not None:
            # Unified partial groups retain the full logical table:
            # remote sentinels are needed to index sparse warm pages.
            # The static plan handles all groups before the worker
            # performs any transfer-specific SWA clipping.
            return blocks.get_block_ids()
        unhashed_local_block_ids: BlockIds = (
            blocks.get_unhashed_block_ids_all_groups()
            if num_external_tokens > 0
            else ()
        )
        return self.get_sw_clipped_blocks(unhashed_local_block_ids)

    def prepare_load_meta(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        """Build ahead the block lists update_state_after_alloc records for a
        remote prefill of ``request`` and the ReqMeta build_connector_meta makes
        from them; both reuse them while the request's blocks are unchanged."""
        params = request.kv_transfer_params
        if not (
            params
            and params.get("do_remote_prefill")
            and params.get("remote_block_ids")
            and all(p in params for p in _REMOTE_PARAMS)
        ):
            return
        local_block_ids = self._load_block_ids(request, blocks, num_external_tokens)
        self._prepared_loads[request.request_id] = (
            _group_sizes(blocks),
            local_block_ids,
            self._recv_req_meta(request.request_id, request, local_block_ids),
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector update_state_after_alloc: "
            "num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_decode") or (
            params.get("do_remote_prefill") and self.is_bidirectional_kv_xfer_enabled
        ):
            self._reqs_in_batch.add(request.request_id)
        if self.use_host_buffer and params.get("do_remote_decode"):
            # NOTE: when accelerator is not directly supported by Nixl,
            # prefilled blocks need to be saved to host memory before transfer.
            self._reqs_need_save[request.request_id] = request
        elif params.get("do_remote_prefill") or (
            params.get("do_remote_decode")
            and self.is_bidirectional_kv_xfer_enabled
            and not params.get("_remote_blocks_processed")
        ):
            if params.get("remote_block_ids"):
                if all(p in params for p in _REMOTE_PARAMS):
                    # If remote_blocks and num_external_tokens = 0, we have
                    # a full prefix cache hit on the local node. We need to call
                    # send_notif in _read_blocks to free the memory on the remote node.

                    # (getattr: unit tests build schedulers without __init__.)
                    prepared = getattr(self, "_prepared_loads", {}).get(
                        request.request_id
                    )
                    if prepared is not None and prepared[0] == _group_sizes(blocks):
                        local_block_ids = prepared[1]
                    else:
                        local_block_ids = self._load_block_ids(
                            request, blocks, num_external_tokens
                        )

                    # Get unhashed blocks to pull from remote. Mind that a full prefix
                    # cache hit is indicated with an empty list.
                    self._reqs_need_recv[request.request_id] = (
                        request,
                        local_block_ids,
                    )

                else:
                    logger.warning(
                        "Got invalid KVTransferParams: %s. This "
                        "request will not utilize KVTransfer",
                        params,
                    )
            else:
                assert num_external_tokens == 0
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False
            params["_remote_blocks_processed"] = True
            if _PREEMPT_TRACE:
                logger.info(
                    "ukv-preempt consume: req=%s preemptions=%d "
                    "external_tokens=%d -> do_remote_prefill cleared",
                    request.request_id,
                    request.num_preemptions,
                    num_external_tokens,
                )

    def request_finished(
        self,
        request: "Request",
        block_ids: "BlockIds",
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        from vllm.v1.request import RequestStatus

        getattr(self, "_prepared_loads", {}).pop(request.request_id, None)
        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector request_finished(%s), request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params:
            return False, None

        is_p_node = bool(params.get("do_remote_decode"))
        is_d_node = not is_p_node

        # Stop heartbeating for aborted requests that never reached finished_recving:
        # normal path cleans up in update_connector_output.
        self._stop_heartbeat(request.request_id)
        self._unified_kv_partial_reqs.discard(request.request_id)

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled, e.g. via the
            # abort_immediately path used to clean up KV-transfer requests
            # rejected at the D-side serving layer).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            self._reqs_need_recv[request.request_id] = (request, [])
            params["do_remote_prefill"] = False
            return False, None

        archive = getattr(self, "_archive", None)
        if (
            is_d_node
            and archive is not None
            and archive.request_finished(request, block_ids)
        ):
            return True, None
        if is_d_node and not self.is_bidirectional_kv_xfer_enabled:
            return False, None

        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(request.request_id)
            # Clear _reqs_need_save if a request is aborted as partial prefill.
            self._reqs_need_save.pop(request.request_id, None)
            self.discard_early_peer_fetch_install(request.request_id)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        complete_remote_block_ids = block_ids
        remote_num_tokens = 0
        if delay_free_blocks:
            # Prefill request on remote. It will be read from D upon completion
            request_kv_blocks_ttl = self._kv_lease_duration
            if is_p_node and self._unified_kv_conserve_pool():
                # Conservation hands the request's rows to the consumer; the
                # consumer's terminal notification (held while writebacks
                # retire) drives retirement, and this lease is only the
                # dead-peer backstop. 30s could retire a request whose
                # WARM_DONE / writebacks were still queued behind an
                # admission-burst bind retry, producing an owner-identity
                # mismatch on the straggler; 3 minutes outlives any
                # alive-but-slow consumer.
                request_kv_blocks_ttl = max(request_kv_blocks_ttl, 180)
            if is_d_node:
                # For blocks pinned on D, use a simpler timeout for now instead of a
                # lease mechanism as turn2 request is client-driven.
                request_kv_blocks_ttl = self.decoder_kv_blocks_ttl
            logger.debug(
                "NIXLConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                request_kv_blocks_ttl,
            )
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + request_kv_blocks_ttl
            )
            # NOTE HMA will "mark" empty/null blocks in groups with 0s (eg SWA ones),
            # trimming down after allocating for the whole sequence length. Empty
            # blocks are always at the start of the list.
            # Here we "unpad" blocks to send the actual remote blocks to be read.
            block_ids = self.get_sw_clipped_blocks(block_ids)

            remote_num_tokens = request.num_computed_tokens

        handoff = None
        if is_p_node:
            import logging

            logging.getLogger(__name__).warning(
                "UKV producer handoff: is_p_node=True req=%s", request.request_id
            )
            handoff = self._build_unified_kv_producer_handoff(
                request, complete_remote_block_ids
            )
        output_params = dict(
            do_remote_prefill=is_p_node,
            do_remote_decode=is_d_node,
            remote_block_ids=(
                complete_remote_block_ids if handoff is not None else block_ids
            ),
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
            remote_num_tokens=remote_num_tokens,
            request_generation=request.request_generation,
        )
        pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        if pp_size > 1:
            # The peer must split the layers the same way: it pairs stage by
            # stage with this engine's workers.
            output_params["pp_size"] = pp_size
            output_params["pp_layer_split"] = self.kv_cache_config.pp_layer_split
        if handoff is not None:
            self._unified_kv_producer_handoffs[request.request_id] = handoff
            output_params = with_unified_kv_request_handoff(output_params, handoff)
            # §5.1: the consumer only stores this id and hands it back, so the
            # producer's page table stays private to the producer.
            prefill_request_id = self.allocate_prefill_request_id(request.request_id)
            output_params["prefill_request_id"] = prefill_request_id
            # §5.2: the rows the id resolves to are installed on the producer
            # worker. ``complete_remote_block_ids`` is the full logical table the
            # consumer indexes into, so it is what the engine must be able to
            # resolve — not the SWA-clipped view used for the warm transfer.
            self.record_handoff_peer_fetch_page_table(
                request.request_id, prefill_request_id, complete_remote_block_ids
            )
            if getattr(self, "_serves_apc_restore", False):
                output_params["apc_restore"] = True
                if getattr(self, "_serves_store_export", False):
                    output_params["ukv_export"] = True
        if UNIFIED_KV_HANDOFF_PARAM in params and not is_p_node:
            output_params[UNIFIED_KV_HANDOFF_PARAM] = params[UNIFIED_KV_HANDOFF_PARAM]
        return delay_free_blocks, output_params
