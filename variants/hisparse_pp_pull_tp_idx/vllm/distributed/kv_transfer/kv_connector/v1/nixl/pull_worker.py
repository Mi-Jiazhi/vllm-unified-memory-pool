# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    EngineTransferInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Slack (seconds) subtracted from D's exported block-expiry deadline on the turn-2
# readback, absorbing clock-offset error and read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    # Producer-side PP>1 with HMA/packed KV caches is supported; consumer-side
    # PP>1 remains rejected in NixlBaseConnectorWorker.__init__.
    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Registration generation of each remote engine's loaded agent.
        self._remote_registration_generations: dict[EngineId, int] = {}

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # Full local hits and aborted cleanup only notify P; no recv is awaited.
            # On a full local hit:
            # - Notification failure must not fail the request: its KV is local.
            # - Receive completion must not be reported: num_external_tokens == 0,
            #   so the scheduler never entered WAITING_FOR_REMOTE_KVS to begin with.
            # Aborted cleanup requests have already been removed from the scheduler.
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: only PCP rank 0 serves the KV, so this rank
            # has nothing to send. Report the requests as sent right away so
            # the scheduler-side aggregation (world_size workers, and any
            # sibling connector inside a MultiConnector) still completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            return

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        # Deadlines are stamped with the scheduler process's perf_counter,
        # which is not comparable to ours when the worker runs in another
        # process on another node (perf_counter epochs differ by boot time).
        # Rebase the remaining TTL onto our clock; broadcast latency only
        # lengthens the lease, which is the safe direction. A cross-node
        # epoch gap larger than the TTL otherwise expires the lease on
        # arrival and the blocks are freed before D reads them.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)

    def _is_turn2_read_expired(self, meta: ReqMeta) -> bool:
        """Whether D's cached blocks for this turn-2 readback have (nearly) expired."""
        assert meta.remote is not None
        blocks_expiry_time = meta.remote.blocks_expiry_time
        # Deadline may be absent (router may not forward it) -> read as usual.
        if blocks_expiry_time is None or not meta.local_physical_block_ids:
            return False
        clock_offset = self._engine_clock_offset[meta.remote.engine_id]
        deadline = blocks_expiry_time - clock_offset
        return time.perf_counter() + _KV_BLOCKS_EXPIRY_SAFETY_MARGIN >= deadline

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if engine_id in self._invalid_remote_engines:
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return
        generation = meta.remote.registration_generation
        if self._remote_registration_generations.get(engine_id, 0) < generation:
            # The remote registered its KV cache again, eg after a sleep.
            if engine_id in self._remote_agents:
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            self._remote_registration_generations[engine_id] = generation
        if engine_id not in self._remote_agents:
            # Also re-handshakes queued requests that outlived invalid-peer cleanup.
            self._background_nixl_handshake(req_id, engine_id, meta)
            return
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        if self._bidirectional_kv_xfer_enabled and self._is_turn2_read_expired(meta):
            logger.warning(
                "Declining expired remote read for %s from engine %s.",
                req_id,
                engine_id,
            )
            self.xfer_stats.record_kv_expired_req()
            # KV expiry is reported separately from transport failures, so only
            # the state cleanup side of _handle_failed_transfer runs here.
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        if any(len(group) > 0 for group in meta.local_block_ids):
            # The scheduler waits for finished_recving from *every* worker.
            # Under DCP a rank's slice can legitimately come out empty when its
            # interleaved positions fall past the end of the sequence. _read_blocks
            # then takes the notify-only path without registering a transfer.
            # Seed the entry so this rank still reports completion.
            self._recving_transfers.setdefault(req_id, [])

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        dcp_active = self.dcp_size > 1 or remote_info.remote_dcp_size > 1
        local_block_ids = meta.local_physical_block_ids
        remote_logical_block_ids = meta.remote.block_ids
        remote_kernel_block_ids: BlockIds | None = None
        remote_pp_size = max(1, meta.pp_size)
        accum_blocks_to_zero: list[set[int]] | None = None
        read_agent_keys: set[tuple[int, int]] = set()
        single_source_rank_only = True

        for remote_pp_rank in range(remote_pp_size):
            remote_region_groups = self._get_dst_region_group_ids(
                engine_id, remote_pp_rank
            )
            local_region_groups = self.region_group_ids or remote_region_groups
            pairs = self._get_dst_pairs(engine_id, remote_pp_rank)
            if not local_block_ids or not pairs.remote:
                # Region expansion cannot index empty groups or an empty PP
                # stage. Pass empty specs so _read_blocks notifies P to free
                # its lease.
                read_specs = [
                    ReadSpec(remote_rank=rank, local_block_ids=[], remote_block_ids=[])
                    for rank in plan.all_source_ranks
                ]
            elif (
                not pairs.groups_match
                or len(remote_logical_block_ids) != len(local_block_ids)
            ) and (
                pairs.remote != pairs.local or len(pairs.local) != self.num_regions
            ):
                # The two sides group and pack layers differently (e.g. a
                # HiSparse decoder behind a non-HiSparse or PP>1 prefill): read
                # each pair at its layer's cache-group blocks on either side.
                if accum_blocks_to_zero is None:
                    accum_blocks_to_zero = [set() for _ in range(self.num_regions)]
                read_specs = self._pair_mapped_read_specs(
                    meta,
                    plan.all_source_ranks,
                    remote_info,
                    dcp_active,
                    pairs,
                    accum_blocks_to_zero=accum_blocks_to_zero,
                )
            elif not pairs.groups_match:
                # The two sides put some layer in different cache groups: read
                # each region at its own blocks.
                if not self.use_mla or self._has_mamba:
                    raise NotImplementedError(
                        "Different NIXL cache-group layouts are only supported for "
                        "pure MLA models"
                    )
                if self.block_size != remote_info.remote_block_size:
                    raise NotImplementedError(
                        "Region-mapped NIXL transfers require matching physical "
                        "block sizes"
                    )
                if remote_kernel_block_ids is None:
                    remote_kernel_block_ids = self._logical_to_kernel_block_ids(
                        remote_logical_block_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                remote_by_region = self._block_ids_by_region(
                    remote_kernel_block_ids, remote_region_groups
                )
                local_by_region = self._block_ids_by_region(
                    local_block_ids, local_region_groups
                )
                num_computed_blocks = None
                num_remote_blocks = None
                if (
                    meta.remote.num_tokens is not None
                    and meta.local_num_computed_blocks
                    and all(group >= 0 for group in local_region_groups)
                    and all(group >= 0 for group in remote_region_groups)
                ):
                    transfer_groups = self.kv_cache_config.transfer_group_ids
                    num_computed_blocks = [
                        meta.local_num_computed_blocks[transfer_groups[group]]
                        * self._physical_blocks_per_logical_kv_block
                        for group in local_region_groups
                    ]
                    num_remote_blocks = cdiv(
                        meta.remote.num_tokens, remote_info.remote_block_size
                    )
                elif any(local_by_region) and (
                    dcp_active
                    or remote_info.remote_physical_blocks_per_logical
                    != self._physical_blocks_per_logical_kv_block
                ):
                    raise NotImplementedError(
                        "Region-mapped pulls with DCP or different logical block "
                        "sizes require remote_num_tokens, per-group prefix counts "
                        "and unshared regions"
                    )
                read_specs = [
                    ReadSpec(
                        rank,
                        *self._apply_prefix_caching_by_region(
                            local_by_region,
                            remote_by_region,
                            num_computed_blocks=num_computed_blocks,
                            num_remote_blocks=num_remote_blocks,
                            remote_rank=rank,
                            remote_dcp_size=remote_info.remote_dcp_size,
                        ),
                        block_ids_by_region=True,
                    )
                    for rank in plan.all_source_ranks
                ]
                if accum_blocks_to_zero is None:
                    accum_blocks_to_zero = [set() for _ in range(self.num_regions)]
                for r, blocks in enumerate(local_by_region):
                    num_read = sum(len(spec.local_block_ids[r]) for spec in read_specs)
                    accum_blocks_to_zero[r].update(blocks[num_read:])
            else:
                if remote_kernel_block_ids is None:
                    remote_kernel_block_ids = self._logical_to_kernel_block_ids(
                        remote_logical_block_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                num_groups = len(meta.local_block_ids)

                def group_ids(block_ids: BlockIds, rank: int) -> list[list[int]]:
                    return [
                        list(block_ids[g])
                        if rank in plan.source_ranks_per_group[g]
                        else []
                        for g in range(num_groups)
                    ]

                read_specs = []
                for rank in plan.all_source_ranks:
                    if dcp_active:
                        local_ids = group_ids(meta.local_block_ids, rank)
                        remote_ids = group_ids(remote_logical_block_ids, rank)
                        for g in range(num_groups):
                            if not local_ids[g] or not _is_attention_spec(
                                self._group_spec_types[g]
                            ):
                                continue
                            local_ids[g], remote_ids[g] = (
                                self._apply_dcp_prefix_caching(
                                    local_ids[g],
                                    remote_ids[g],
                                    remote_rank=rank,
                                    local_dcp_size=self.dcp_size,
                                    local_dcp_rank=self.dcp_rank,
                                    remote_dcp_size=remote_info.remote_dcp_size,
                                    local_num_computed_blocks=(
                                        meta.local_num_computed_blocks[g]
                                    ),
                                )
                            )
                        local_physical_ids = self._logical_to_kernel_block_ids(
                            local_ids, self._physical_blocks_per_logical_kv_block
                        )
                        remote_physical_ids = self._logical_to_kernel_block_ids(
                            remote_ids,
                            remote_info.remote_physical_blocks_per_logical,
                        )
                    else:
                        local_physical_ids = group_ids(
                            meta.local_physical_block_ids, rank
                        )
                        remote_physical_ids = group_ids(remote_kernel_block_ids, rank)
                    read_specs.append(
                        ReadSpec(
                            remote_rank=rank,
                            local_block_ids=local_physical_ids,
                            remote_block_ids=remote_physical_ids,
                        )
                    )

            # D may have to perform multiple reads from different remote ranks.
            # Pure MLA reads once because its cache is replicated. Hybrid
            # MLA+SSM still needs one read per SSM source rank. With DCP, pure
            # MLA may also read from multiple ranks (disjoint token slices).
            if self.use_mla and tp_ratio < 0 and not self._has_mamba and not dcp_active:
                assert len(read_specs) == 1
            if len(read_specs) != 1:
                single_source_rank_only = False

            for i, spec in enumerate(read_specs):
                remote_block_size = remote_info.remote_block_size
                logger.debug(
                    "Remote agent %s available, calling _read_blocks"
                    " on remote pp_rank %s rank %s with remote block size %s "
                    "for req %s",
                    meta.remote.engine_id,
                    remote_pp_rank,
                    spec.remote_rank,
                    remote_block_size,
                    req_id,
                )
                # Get side handles.
                if tp_ratio < 0 and (not self.use_mla or len(read_specs) > 1):
                    # Remote tp_size > local tp_size: we must perform multiple
                    # reads. Get the memory chunk onto which we will write to.
                    split_key = (tp_ratio, remote_block_size)
                    local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[
                        split_key
                    ][i]
                    local_dram_handle = (
                        self._dram_src_handles_by_tp_ratio[split_key][i]
                        if self._mixed_mem_types
                        else None
                    )
                else:
                    # Single read from remote, we write to the whole memory region.
                    # Also handle remote block size different from local block size.
                    local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                        remote_block_size
                    ]
                    local_dram_handle = (
                        self._dram_src_handles_by_block_size[remote_block_size]
                        if self._mixed_mem_types
                        else None
                    )

                # Destination handle: (remote_engine_id, pp_rank) -> rank -> handle.
                remote_xfer_side_handle = (
                    self._get_dst_xfer_side_handle(
                        meta.remote.engine_id, spec.remote_rank, remote_pp_rank
                    )
                    if pairs.remote
                    else -1
                )

                # Once a read routes the request to failure reporting, the
                # scheduler may free and reuse its blocks, so no sibling READs
                # may be posted (and P must not be notified).
                if not self._read_blocks(
                    read_spec=spec,
                    request_id=req_id,
                    dst_engine_id=meta.remote.engine_id,
                    remote_request_id=meta.remote.request_id,
                    local_xfer_side_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    expected_consumers=plan.local_consumers,
                    awaiting_kvs=meta.awaiting_kvs,
                    remote_pp_rank=remote_pp_rank,
                ):
                    return
                read_agent_keys.add((remote_pp_rank, spec.remote_rank))

        if accum_blocks_to_zero is not None:
            meta.region_blocks_to_zero = [
                sorted(blocks) for blocks in accum_blocks_to_zero
            ]

        if self.use_mla and tp_ratio < 0 and single_source_rank_only:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            # Same thing for DCP (tp_size == dcp_size), so the raw tp_ratio already
            # reflects whether any remote replica is left unchosen.
            notif_id = f"{meta.remote.request_id}:{plan.local_consumers}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify not in read_agent_keys:
                    try:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)
                    except Exception as e:
                        self._log_failure(
                            failure_type="notification_failed",
                            msg="Remote rank will not update request state. "
                            "This may indicate network issues.",
                            req_id=req_id,
                            error=e,
                            dst_engine_id=meta.remote.engine_id,
                            remote_rank=rank_to_notify[1],
                            remote_agent_name=agent,
                        )
                        self.xfer_stats.record_failed_notification()

    def _fit_remote_pages_to_host_blocks(
        self, nixl_agent_meta: NixlAgentMetadata, partner: Sequence[int]
    ) -> None:
        """Shrink remote pages paired with host-resident blocks to their size.

        A peer's packed device row gives each layer an aligned page slot whose
        data is a prefix of the slot, while a HiSparse host pool stores the same
        page without the alignment tail. Reads into the host block take only the
        bytes it holds.
        """
        if not self._mixed_mem_types:
            return
        for position, local in enumerate(partner):
            if local < 0 or self.region_mem_types[local] != "DRAM":
                continue
            local_len = self.block_len_per_layer[local]
            if local_len < nixl_agent_meta.block_lens[position]:
                nixl_agent_meta.block_lens[position] = local_len

    def _pair_mapped_read_specs(
        self,
        meta: ReqMeta,
        source_ranks: Sequence[int],
        remote_info: EngineTransferInfo,
        dcp_active: bool,
        pairs: _RegionPairs,
        *,
        accum_blocks_to_zero: list[set[int]] | None = None,
    ) -> list[ReadSpec]:
        """Read specs listing block IDs per region pair.

        Pair ``k`` reads the peer's blocks of its layer's cache group
        ``pairs.remote_group[k]`` into the local blocks of ``pairs.group[k]``.
        """
        remote_groups = pairs.remote_group
        if remote_groups is None or any(group < 0 for group in remote_groups):
            raise NotImplementedError(
                "Pair-mapped NIXL reads need the peer's cache group of every "
                "paired layer"
            )
        if not self.use_mla or self._has_mamba:
            raise NotImplementedError(
                "Pair-mapped NIXL reads are only supported for pure MLA models"
            )
        if dcp_active or self.block_size != remote_info.remote_block_size:
            raise NotImplementedError(
                "Pair-mapped NIXL reads require matching block sizes and no DCP"
            )
        assert meta.remote is not None
        remote_block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids, remote_info.remote_physical_blocks_per_logical
        )
        local_by_pair = [
            list(meta.local_physical_block_ids[group]) for group in pairs.group
        ]
        remote_by_pair = [list(remote_block_ids[group]) for group in remote_groups]
        # Groups of one layer page the same tokens at the same block size on
        # both sides, so each pair end-trims like `_apply_prefix_caching`.
        read_specs = [
            ReadSpec(
                rank,
                *self._apply_prefix_caching_by_region(local_by_pair, remote_by_pair),
                block_ids_by_pair=True,
            )
            for rank in source_ranks
        ]
        # Zero what no read covers, in the local region each pair writes.
        blocks_to_zero = (
            accum_blocks_to_zero
            if accum_blocks_to_zero is not None
            else [set() for _ in range(self.num_regions)]
        )
        for k, blocks in enumerate(local_by_pair):
            num_read = sum(len(spec.local_block_ids[k]) for spec in read_specs)
            blocks_to_zero[pairs.local[k]].update(blocks[num_read:])
        if accum_blocks_to_zero is None:
            meta.region_blocks_to_zero = [sorted(blocks) for blocks in blocks_to_zero]
        return read_specs

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        expected_consumers: int,
        awaiting_kvs: bool,
        remote_pp_rank: int = 0,
    ) -> bool:
        """Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        Returns True when the read was posted (or was unnecessary), False
        when the request was routed to failure reporting — the caller must
        not post further transfers for it.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        if block_size_ratio > 1:
            if read_spec.block_ids_by_region or read_spec.block_ids_by_pair:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            local_block_ids, remote_block_ids = (
                self._map_block_ids_for_block_size_ratio(
                    local_block_ids, remote_block_ids, block_size_ratio
                )
            )
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of local workers that will notify this producer worker.
        # Propagate on notification so dst worker can wait before freeing.
        notif_id = f"{remote_request_id}:{expected_consumers}".encode()

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if not any(len(group) > 0 for group in local_block_ids):
            # A full prefix cache hit is indicated with an empty list.
            agent_name = self._remote_agents[dst_engine_id][
                (remote_pp_rank, remote_rank)
            ]
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()
            # Report even on notification failure: the KV is already local, and
            # an unreported parked request would hold its blocks forever.
            # Notify-only recvs must stay unreported (scheduler asserts).
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
            return True

        if not (read_spec.block_ids_by_region or read_spec.block_ids_by_pair):
            assert (
                len(remote_block_ids)
                == len(local_block_ids)
                == len(self.kv_cache_config.transfer_groups)
            )
            if not (self.dcp_size > 1 or remote_info.remote_dcp_size > 1):
                local_block_ids, remote_block_ids = self._apply_prefix_caching(
                    decode_block_ids=local_block_ids,
                    prefill_block_ids=remote_block_ids,
                    decode_physical_per_logical=(
                        self._physical_blocks_per_logical_kv_block
                    ),
                    prefill_physical_per_logical=(
                        remote_info.remote_physical_blocks_per_logical
                    ),
                )

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids. Pair k reads remote region pairs.remote[k] into local
        # region pairs.local[k], at its cache group's blocks (its own regions'
        # blocks for region-mapped reads).
        pairs = self._get_dst_pairs(dst_engine_id, remote_pp_rank)
        if read_spec.block_ids_by_pair:
            remote_keys = local_keys = range(len(pairs.remote))
        elif read_spec.block_ids_by_region:
            remote_keys, local_keys = pairs.remote, pairs.local
        else:
            remote_keys = local_keys = pairs.group
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self._get_dst_num_blocks(dst_engine_id, remote_pp_rank),
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=self._get_dst_region_num_blocks(
                dst_engine_id, remote_pp_rank
            ),
            pairs=(pairs.remote, remote_keys),
            ssm_regions=pairs.remote_ssm_regions,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=(self.dst_region_num_blocks.get(self.engine_id) or None),
            pairs=(pairs.local, local_keys),
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        # Prepare transfer with Nixl.
        handle = None
        try:
            if self._mixed_mem_types:
                self._read_blocks_mixed(
                    request_id=request_id,
                    local_block_size_key=remote_info.remote_block_size,
                    local_device_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    local_block_descs_ids=local_block_descs_ids,
                    remote_block_descs_ids=remote_block_descs_ids,
                    notif_agent=self._remote_agents[dst_engine_id][
                        (remote_pp_rank, remote_rank)
                    ],
                    notif_id=notif_id,
                )
                return True
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )

            # Begin async xfer.
            self.nixl_wrapper.transfer(handle)

            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
            return True
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Deferring failure reporting until outstanding transfers finish",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            if not self._handle_failed_transfer(
                request_id, handle, self._recv_failures
            ):
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            return False

    def _read_blocks_mixed(
        self,
        request_id: str,
        local_block_size_key: int,
        local_device_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        local_block_descs_ids: np.ndarray,
        remote_block_descs_ids: np.ndarray,
        notif_agent: str,
        notif_id: bytes,
    ) -> None:
        """Split a READ across the local DRAM and device descriptor lists."""
        desc_is_dram = self._desc_is_dram_by_block_size[local_block_size_key]
        desc_pos = self._desc_pos_by_block_size[local_block_size_key]
        local_ids = np.asarray(local_block_descs_ids)
        remote_ids = np.asarray(remote_block_descs_ids)
        is_dram = desc_is_dram[local_ids]

        if self._skip_dram_xfer:
            # TP rank 0 reads the DRAM (shared host pool) part for every
            # local rank; keep only the device part. Register the request
            # even if nothing is left, so it still completes and notifies.
            keep = ~is_dram
            local_ids = local_ids[keep]
            remote_ids = remote_ids[keep]
            is_dram = is_dram[keep]
            self._recving_transfers.setdefault(request_id, [])
        assert local_dram_handle is not None or not is_dram.any()
        reads = (
            (is_dram, local_dram_handle),
            (~is_dram, local_device_handle),
        )
        handles: list[int] = []
        try:
            for mask, local_handle in reads:
                if mask.any():
                    handles.append(
                        self.nixl_wrapper.make_prepped_xfer(
                            "READ",
                            local_handle,
                            desc_pos[local_ids[mask]],
                            remote_xfer_side_handle,
                            remote_ids[mask],
                        )
                    )
        except Exception:
            for handle in handles:
                if not self._try_release_xfer_handle(request_id, handle):
                    self._recving_transfers[request_id].append(handle)
            raise

        self._pending_recv_notifs.setdefault(request_id, []).append(
            (notif_agent, notif_id)
        )
        for i, handle in enumerate(handles):
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception:
                for unstarted in handles[i:]:
                    if not self._try_release_xfer_handle(request_id, unstarted):
                        self._recving_transfers[request_id].append(unstarted)
                raise
            self._recving_transfers[request_id].append(handle)

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP or DCP
        scenario), wait for all consumers to be done pulling.

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
                    continue

                req_id, expected_consumers = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    self.xfer_stats.record_notification_after_expiry()
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # Every reader of this req_id reports the same count (it's
                # derived from aggregate topology, not the specific rank),
                # so repeated notifications never disagree on it.
                self.expected_consumer_notifications_by_req[req_id] = int(
                    expected_consumers
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == self.expected_consumer_notifications_by_req[req_id]
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    del self.expected_consumer_notifications_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
