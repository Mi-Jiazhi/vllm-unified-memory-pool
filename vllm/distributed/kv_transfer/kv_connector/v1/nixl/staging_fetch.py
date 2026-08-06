# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NIXL READ backend for Unified KV staging pages."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from vllm.v1.unified_kv.staging_fetch import (
    StagingFetchTicket,
    StagingPageGeometry,
    StagingPageRequest,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )
    from vllm.v1.unified_kv.staging import StagingArena


class NixlStagingFetchTicket(StagingFetchTicket):
    def __init__(
        self,
        worker: NixlPullConnectorWorker,
        handles: list[int],
        *,
        default_timeout_s: float,
    ) -> None:
        self._worker = worker
        self._handles = handles
        self._default_timeout_s = default_timeout_s
        self._closed = False

    def wait(self, timeout_s: float | None = None) -> None:
        if self._closed:
            raise RuntimeError("Unified KV NIXL staging ticket is already closed.")
        timeout_s = self._default_timeout_s if timeout_s is None else timeout_s
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}.")
        deadline = time.monotonic() + timeout_s
        pending = list(self._handles)
        active = set(pending)
        try:
            while pending:
                in_progress: list[int] = []
                for handle in pending:
                    state = self._worker.nixl_wrapper.check_xfer_state(handle)
                    if state == "DONE":
                        telemetry = self._worker.nixl_wrapper.get_xfer_telemetry(handle)
                        self._worker.xfer_stats.record_transfer(telemetry)
                        self._worker.nixl_wrapper.release_xfer_handle(handle)
                        self._worker._active_demand_fetch_handles.discard(handle)
                        active.discard(handle)
                    elif state == "PROC":
                        in_progress.append(handle)
                    else:
                        raise RuntimeError(
                            "Unified KV NIXL staging transfer failed with state "
                            f"{state!r}."
                        )
                pending = in_progress
                if pending:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Unified KV NIXL staging transfer timed out after "
                            f"{timeout_s} seconds."
                        )
                    time.sleep(0.0001)
        except Exception:
            for handle in active:
                try:
                    self._worker.nixl_wrapper.release_xfer_handle(handle)
                finally:
                    self._worker._active_demand_fetch_handles.discard(handle)
            self._closed = True
            self._handles.clear()
            self._worker.xfer_stats.record_failed_transfer()
            raise
        self._closed = True
        self._handles.clear()

    def close(self) -> None:
        if self._closed:
            return
        for handle in self._handles:
            try:
                self._worker.nixl_wrapper.release_xfer_handle(handle)
            finally:
                self._worker._active_demand_fetch_handles.discard(handle)
        self._handles.clear()
        self._closed = True


class NixlUnifiedKVStagingFetchBackend:
    """Resolve logical pages and READ them directly into a staging arena."""

    def __init__(
        self,
        worker: NixlPullConnectorWorker,
        arena: StagingArena,
        layer_geometries: Mapping[str, StagingPageGeometry],
    ) -> None:
        buffer = arena.buffer
        if buffer is None or not buffer.is_cuda:
            raise RuntimeError("Unified KV NIXL staging requires a CUDA arena.")
        self._worker = worker
        self._arena = arena
        self._layer_geometries = dict(layer_geometries)
        self._default_timeout_s = float(
            worker.kv_transfer_config.get_from_extra_config(
                "unified_kv_staging_timeout_s", 30.0
            )
        )
        self._local_handles: dict[str, int] = {}

        device_id = buffer.device.index
        if device_id is None:
            raise RuntimeError("Unified KV NIXL staging arena has no CUDA device id.")
        reg_descs = worker.nixl_wrapper.get_reg_descs(
            [(buffer.data_ptr(), buffer.numel(), device_id, "")],
            worker.nixl_memory_type,
        )
        worker.nixl_wrapper.register_memory(reg_descs, backends=worker.nixl_backends)
        worker._registered_descs.append(reg_descs)

        for layer_name, geometry in self._layer_geometries.items():
            if geometry.destination_slot_bytes != arena.geometry.page_bytes:
                raise RuntimeError(
                    f"Unified KV staging geometry for {layer_name!r} has slot "
                    f"{geometry.destination_slot_bytes}, arena uses "
                    f"{arena.geometry.page_bytes}."
                )
            blocks = [
                (
                    buffer.data_ptr() + slot * geometry.destination_slot_bytes,
                    geometry.payload_bytes,
                    device_id,
                )
                for slot in range(arena.capacity_pages)
            ]
            descs = worker.nixl_wrapper.get_xfer_descs(blocks, worker.nixl_memory_type)
            handle = worker.nixl_wrapper.prep_xfer_dlist("NIXL_INIT_AGENT", descs)
            self._local_handles[layer_name] = handle
            worker._staging_local_dlist_handles.append(handle)

    @property
    def layer_geometries(self) -> Mapping[str, StagingPageGeometry]:
        return self._layer_geometries

    def submit_batch(
        self, pages: Sequence[StagingPageRequest]
    ) -> NixlStagingFetchTicket:
        if not pages:
            return NixlStagingFetchTicket(
                self._worker, [], default_timeout_s=self._default_timeout_s
            )
        grouped: dict[tuple[str, int, str], list[tuple[int, int]]] = defaultdict(list)
        for page in pages:
            geometry = self._layer_geometries.get(page.layer_name)
            if geometry is None:
                raise RuntimeError(
                    f"Unified KV NIXL has no staging geometry for {page.layer_name!r}."
                )
            meta = self._worker._demand_fetch_requests.get(page.request_id)
            if meta is None or meta.remote is None:
                raise RuntimeError(
                    f"Unified KV NIXL has no producer page directory for request "
                    f"{page.request_id!r}."
                )
            if page.namespace_id >= len(meta.remote.block_ids):
                raise IndexError(
                    f"Unified KV namespace {page.namespace_id} is out of range for "
                    f"request {page.request_id!r}."
                )
            group_blocks = meta.remote.block_ids[page.namespace_id]
            if page.logical_page_id >= len(group_blocks):
                raise IndexError(
                    f"Unified KV logical page {page.logical_page_id} is out of "
                    f"range for request {page.request_id!r}, namespace "
                    f"{page.namespace_id}."
                )
            producer_block_id = group_blocks[page.logical_page_id]
            if producer_block_id < 0:
                raise RuntimeError(
                    f"Unified KV producer page resolved to invalid block "
                    f"{producer_block_id}."
                )
            engine_id = meta.remote.engine_id
            remote_info = self._worker.transfer_topo.get_engine_info(engine_id)
            if remote_info.remote_tp_size != self._worker.world_size:
                raise RuntimeError(
                    "Unified KV NIXL demand fetch currently requires equal P/D "
                    f"TP, got P={remote_info.remote_tp_size}, "
                    f"D={self._worker.world_size}."
                )
            remote_rank = self._worker.tp_rank
            regions = self._worker.remote_packed_layer_regions.get(engine_id, {}).get(
                remote_rank
            )
            if regions is None or page.layer_name not in regions:
                raise RuntimeError(
                    f"Unified KV NIXL has no remote packed region for layer "
                    f"{page.layer_name!r}, engine {engine_id}, rank {remote_rank}."
                )
            region = regions[page.layer_name]
            if region.namespace_id != page.namespace_id:
                raise RuntimeError(
                    f"Unified KV namespace mismatch for {page.layer_name!r}: "
                    f"request={page.namespace_id}, region={region.namespace_id}."
                )
            if producer_block_id >= region.num_blocks:
                raise IndexError(
                    f"Unified KV producer block {producer_block_id} exceeds "
                    f"region capacity {region.num_blocks}."
                )
            remote_desc_id = (
                region.region_ordinal * region.num_blocks + producer_block_id
            )
            grouped[(engine_id, remote_rank, page.layer_name)].append(
                (page.staging_slot, remote_desc_id)
            )

        handles: list[int] = []
        try:
            for (
                engine_id,
                remote_rank,
                layer_name,
            ), descriptor_pairs in grouped.items():
                remote_handle = self._worker.remote_packed_layer_xfer_handles.get(
                    engine_id, {}
                ).get(remote_rank)
                if remote_handle is None:
                    raise RuntimeError(
                        f"Unified KV NIXL has no remote descriptor handle for "
                        f"engine {engine_id}, rank {remote_rank}."
                    )
                local_ids = [pair[0] for pair in descriptor_pairs]
                remote_ids = [pair[1] for pair in descriptor_pairs]
                handle = self._worker.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    self._local_handles[layer_name],
                    local_ids,
                    remote_handle,
                    remote_ids,
                    notif_msg="",
                )
                self._worker._active_demand_fetch_handles.add(handle)
                handles.append(handle)
                self._worker.nixl_wrapper.transfer(handle)
                self._worker._engine_last_active[engine_id] = time.perf_counter()
        except Exception:
            for handle in handles:
                try:
                    self._worker.nixl_wrapper.release_xfer_handle(handle)
                finally:
                    self._worker._active_demand_fetch_handles.discard(handle)
            raise
        return NixlStagingFetchTicket(
            self._worker, handles, default_timeout_s=self._default_timeout_s
        )

    def finish_requests(self, finished_req_ids: set[str]) -> None:
        self._worker._demand_terminal_pending.update(
            finished_req_ids & self._worker._demand_fetch_requests.keys()
        )
