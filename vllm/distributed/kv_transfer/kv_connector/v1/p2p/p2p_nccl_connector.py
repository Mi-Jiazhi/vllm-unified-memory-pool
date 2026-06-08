# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import regex as re
import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_engine import (
    P2pNcclEngine,
)
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
from vllm.v1.lserve_kv_cache import LServeKVCacheSpec
from vllm.v1.lserve_unified_kv import (
    LSERVE_REMOTE_BLOCK_ID,
    append_lserve_score_topk_warm_pages,
    get_unified_kv_warm_policy,
    is_lserve_unified_kv_enabled,
    read_lserve_layer_score_topk_warm_pages,
    read_lserve_score_topk_reserve_pages,
    read_lserve_score_topk_warm_pages,
    select_lserve_unified_kv_warm_pages,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)
LServeLayerInfo = tuple[int, int, str, LServeKVCacheSpec, LServeKVCacheSpec]
LSERVE_PREFILL_HIDDEN_TENSOR_KEY = "__lserve_prefill_hidden__"
LSERVE_UNIFIED_KV_FETCH_REQ_KEY = "__lserve_unified_kv_fetch_req__"
LSERVE_UNIFIED_KV_FETCH_RESP_KEY = "__lserve_unified_kv_fetch_resp__"
LSERVE_UNIFIED_KV_STATS_TENSOR_KEY = "__lserve_unified_kv_stats__"
LSERVE_UNIFIED_KV_FETCH_KIND_PAGE = 0
# Decode→prefill "request fully decoded" notification (Part A0 / D7). The
# producer pins KV blocks for a Unified-KV request until it observes this
# notification from decode (or a timeout backstop fires), so on-demand remote
# retrieval fetches never reference recycled physical blocks.
LSERVE_UNIFIED_KV_DECODE_DONE_KEY = "__lserve_unified_kv_decode_done__"


def _lserve_tma_fetch_peer_store_mode() -> str:
    """Return and normalize the TMA fetch peer-store mode.

    The Unified KV TMA path should use TMA peer stores by default. An explicit
    environment override is still honored for experiments.
    """
    value = os.environ.get("LSERVE_TMA_FETCH_PEER_STORE_MODE", "tma")
    mode = value.strip().lower()
    if mode in {"thread", "thread_store", "thread-store"}:
        canonical = "thread"
    elif mode in {"tma", "tma_store", "tma-store"}:
        canonical = "tma"
    elif mode in {"tma_page", "tma-page", "page_tma", "page-tma", "naive"}:
        canonical = "tma_page"
    else:
        raise ValueError(
            "Invalid LSERVE_TMA_FETCH_PEER_STORE_MODE="
            f"{value!r}. Expected one of: thread, tma, tma_page."
        )
    os.environ["LSERVE_TMA_FETCH_PEER_STORE_MODE"] = canonical
    return canonical


def _p2p_lserve_debug_enabled() -> bool:
    """Return whether LServe P2P transfer debug logging is enabled."""
    value = os.environ.get("LSERVE_PD_DEBUG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _p2p_lserve_profile_enabled() -> bool:
    """Return whether LServe P2P transfer timing logs are enabled."""
    value = os.environ.get("LSERVE_PD_PROFILE", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _p2p_lserve_profile_sync_enabled() -> bool:
    """Return whether P2P profile timers should synchronize CUDA work."""
    value = os.environ.get("LSERVE_PD_PROFILE_SYNC", "1")
    return value.lower() in {"1", "true", "yes", "on"}


def _p2p_profile_sync_cuda(enabled: bool) -> None:
    """Synchronize the current CUDA device when profile timing needs it."""
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


def _lserve_unified_kv_debug_enabled() -> bool:
    """Return whether Unified KV planning debug logging is enabled."""
    value = os.environ.get("LSERVE_UNIFIED_KV_DEBUG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_host_fetch_enabled() -> bool:
    """Return whether host-orchestrated remote fetch service is available.

    Returns True for both 'host' and 'tma' modes:
    - 'host': the primary fetch mechanism
    - 'tma': Phase 4 uses host fetch to retrieve remote pages before
      the TMA persistent kernel path is fully operational
    """
    return (
        is_lserve_unified_kv_enabled()
        and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
        in ("host", "tma")
    )


def _lserve_unified_kv_tma_fetch_enabled() -> bool:
    """Return whether the Unified KV persistent-kernel fetch path is selected."""
    return (
        is_lserve_unified_kv_enabled()
        and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
        == "tma"
    )


def _lserve_unified_kv_service_poll_s() -> float:
    """Return the host service polling interval for Unified KV requests."""
    value = os.environ.get("LSERVE_UNIFIED_KV_SERVICE_POLL_MS", "1")
    try:
        poll_ms = max(0.1, float(value))
    except ValueError:
        poll_ms = 1.0
    return poll_ms / 1000.0


def _lserve_unified_kv_fetch_recv_timeout_s() -> float | None:
    """Return the decode-side timeout for Unified KV fetch responses."""
    value = os.environ.get("LSERVE_UNIFIED_KV_FETCH_RECV_TIMEOUT_SEC", "120")
    try:
        timeout_s = float(value)
    except ValueError:
        return 120.0
    if timeout_s <= 0:
        return None
    return timeout_s


def _lserve_unified_kv_send_timeout_s() -> float:
    """Return the producer-side KV-block pinning timeout (Part A0 / D7).

    The producer keeps a Unified-KV request's KV blocks pinned (delay-free)
    until decode signals completion. This timeout is a backstop so an aborted
    or lost decode cannot strand producer blocks forever. Mirrors NIXL's
    ``VLLM_NIXL_ABORT_REQUEST_TIMEOUT`` (default 480 s).
    """
    value = os.environ.get("LSERVE_UNIFIED_KV_SEND_TIMEOUT", "480")
    try:
        timeout_s = float(value)
    except ValueError:
        return 480.0
    return max(0.0, timeout_s)


def _p2p_lserve_debug_checksum_enabled() -> bool:
    """Return whether LServe P2P debug logs should include small checksums."""
    value = os.environ.get("LSERVE_PD_DEBUG_CHECKSUM", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _p2p_lserve_debug_max_events() -> int:
    """Return the maximum number of P2P debug events emitted per process."""
    value = os.environ.get("LSERVE_PD_DEBUG_MAX_EVENTS", "256")
    try:
        return max(1, int(value))
    except ValueError:
        return 256


def _lserve_prefill_hidden_recv_timeout_s() -> float | None:
    """Return the hidden-state receive timeout, or None for infinite wait."""
    value = os.environ.get("LSERVE_PD_PREFILL_HIDDEN_RECV_TIMEOUT_SEC", "120")
    try:
        timeout_s = float(value)
    except ValueError:
        return 120.0
    if timeout_s <= 0:
        return None
    return timeout_s


def _lserve_kv_recv_timeout_s() -> float | None:
    """Return the LServe KV page receive timeout, or None for infinite wait."""
    value = os.environ.get("LSERVE_PD_KV_RECV_TIMEOUT_SEC", "120")
    try:
        timeout_s = float(value)
    except ValueError:
        return 120.0
    if timeout_s <= 0:
        return None
    return timeout_s


def _lserve_hidden_debug_enabled() -> bool:
    """Return whether hidden-state P2P debug logs are enabled."""
    value = os.environ.get("LSERVE_HIDDEN_DEBUG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _debug_tensor_stats(tensor: torch.Tensor) -> tuple[bool, float, float, float, float]:
    """Return compact float stats for a tensor used in hidden-state debugging."""
    flat = tensor.detach().float().reshape(-1)
    finite = bool(torch.isfinite(flat).all().item())
    return (
        finite,
        float(flat.max().item()),
        float(flat.min().item()),
        float(flat.mean().item()),
        float(torch.linalg.vector_norm(flat).item()),
    )


def _summarize_block_ids(block_ids: torch.Tensor, limit: int = 8) -> str:
    """Return a compact summary of one block-id tensor."""
    prefix = block_ids[:limit].detach().cpu().tolist()
    suffix = "..." if len(block_ids) > limit else ""
    return f"len={len(block_ids)} values={prefix}{suffix}"


def _summarize_group_block_ids(block_ids: tuple[list[int], ...]) -> list[str]:
    """Return compact summaries for Python block-id groups."""
    return [
        f"len={len(group)} values={list(group)[:8]}"
        for group in block_ids
    ]


def _debug_tensor_checksum(tensor: torch.Tensor, limit: int = 4096) -> int | None:
    """Return a small deterministic checksum over a tensor byte prefix."""
    if not _p2p_lserve_debug_checksum_enabled() or tensor.numel() == 0:
        return None
    flat = tensor.detach().reshape(-1)[: min(limit, tensor.numel())]
    return int(flat.to(device="cpu", dtype=torch.uint8).sum().item())


def _lserve_kv_token_bytes(spec: LServeKVCacheSpec) -> int:
    """Return packed K/V bytes per token for one LServe KV-cache spec."""
    pack_factor = 2 if spec.kv_dtype == "int4" else 1
    return (spec.num_kv_heads * spec.head_dim) // pack_factor


@dataclass
class ReqMeta:
    # Request Id
    request_id: str
    # Request block ids for each KV cache group.
    block_ids: tuple[torch.Tensor, ...]
    # Request num tokens
    num_tokens: int
    # Number of tokens requested from external KV on the decode side.
    num_external_tokens: int | None = None
    # Selected retrieval logical pages per KV cache group for Unified KV.
    lserve_retrieval_logical_page_ids: dict[int, torch.Tensor] | None = None
    # Producer-assigned persistent-kernel resident-table slot for Part B.
    lserve_pk_slot: int | None = None
    lserve_pk_slot_epoch: int | None = None

    @property
    def total_num_blocks(self) -> int:
        """Return the total number of physical blocks tracked by this request."""
        return sum(len(group_block_ids) for group_block_ids in self.block_ids)

    def get_group_block_ids(self, group_idx: int) -> torch.Tensor:
        """Return block IDs for one KV cache group or an empty tensor."""
        if group_idx >= len(self.block_ids):
            return torch.empty(0, dtype=torch.long)
        return self.block_ids[group_idx]

    def get_lserve_retrieval_logical_page_ids(
        self,
        group_idx: int,
    ) -> torch.Tensor | None:
        """Return selected retrieval logical page IDs for one group."""
        if not self.lserve_retrieval_logical_page_ids:
            return None
        return self.lserve_retrieval_logical_page_ids.get(group_idx)

    def get_lserve_transfer_block_ids(
        self,
        group_idx: int,
        kv_cache_spec: LServeKVCacheSpec,
    ) -> torch.Tensor:
        """Return physical block IDs that should be transferred for a group."""
        block_ids = self.get_group_block_ids(group_idx)
        if (
            kv_cache_spec.cache_mode != "retrieval"
            or not is_lserve_unified_kv_enabled()
        ):
            return block_ids

        logical_page_ids = self.get_lserve_retrieval_logical_page_ids(group_idx)
        if logical_page_ids is None:
            return block_ids[block_ids != LSERVE_REMOTE_BLOCK_ID]
        if len(logical_page_ids) == 0 or len(block_ids) == 0:
            return torch.empty(0, dtype=torch.long)

        valid_logical_page_ids = [
            int(logical_page_id)
            for logical_page_id in logical_page_ids.tolist()
            if (
                0 <= int(logical_page_id) < len(block_ids)
                and int(block_ids[int(logical_page_id)].item())
                != LSERVE_REMOTE_BLOCK_ID
            )
        ]
        if not valid_logical_page_ids:
            return torch.empty(0, dtype=torch.long)
        index = torch.tensor(valid_logical_page_ids, dtype=torch.long)
        return block_ids.index_select(0, index)

    @staticmethod
    def make_meta(
        request_id: str,
        token_ids: list[int],
        block_ids: tuple[list[int], ...],
        block_size: int,
        num_external_tokens: int | None = None,
        lserve_retrieval_logical_page_ids: dict[int, list[int]] | None = None,
        lserve_pk_slot: int | None = None,
        lserve_pk_slot_epoch: int | None = None,
    ) -> "ReqMeta":
        del block_size
        block_ids_tensor = tuple(
            torch.tensor(group_block_ids, dtype=torch.long)
            for group_block_ids in block_ids
        )
        logical_page_tensors = None
        if lserve_retrieval_logical_page_ids is not None:
            logical_page_tensors = {
                group_idx: torch.tensor(logical_page_ids, dtype=torch.long)
                for group_idx, logical_page_ids in (
                    lserve_retrieval_logical_page_ids.items()
                )
            }
        return ReqMeta(
            request_id=request_id,
            block_ids=block_ids_tensor,
            num_tokens=len(token_ids),
            num_external_tokens=num_external_tokens,
            lserve_retrieval_logical_page_ids=logical_page_tensors,
            lserve_pk_slot=lserve_pk_slot,
            lserve_pk_slot_epoch=lserve_pk_slot_epoch,
        )


@dataclass
class P2pNcclConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta]

    def __init__(self):
        self.requests = []

    def add_request(
        self,
        request_id: str,
        token_ids: list[int],
        block_ids: tuple[list[int], ...],
        block_size: int,
        num_external_tokens: int | None = None,
        lserve_retrieval_logical_page_ids: dict[int, list[int]] | None = None,
        lserve_pk_slot: int | None = None,
        lserve_pk_slot_epoch: int | None = None,
    ) -> None:
        self.requests.append(
            ReqMeta.make_meta(
                request_id,
                token_ids,
                block_ids,
                block_size,
                num_external_tokens=num_external_tokens,
                lserve_retrieval_logical_page_ids=(
                    lserve_retrieval_logical_page_ids
                ),
                lserve_pk_slot=lserve_pk_slot,
                lserve_pk_slot_epoch=lserve_pk_slot_epoch,
            )
        )


class P2pNcclConnector(KVConnectorBase_V1, SupportsHMA):
    LSERVE_PK_MAX_SLOTS = 256

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._requests_need_load: dict[str, Any] = {}
        self.is_producer = self._kv_transfer_config.is_kv_producer
        self.chunked_prefill: dict[
            str, tuple[tuple[list[int], ...], list[int] | None]
        ] = {}
        self._kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        self._ipc_kv_cache_handles: dict[str, bytes] = {}  # layer_name → 64-byte IPC handle
        self._ipc_mapped_kv_ptrs: dict[str, int] = {}  # layer_name → mapped device pointer (decode side)

        # --- Persistent kernel shared buffers (for TMA fetch) ---
        # Prefill side owns: signal_in, request_buffer (raw device pointers)
        # Decode side owns: staging_buffer, completion_signal (raw device pointers)
        self._pk_signal_in: int = 0  # prefill's local signal buffer ptr
        self._pk_request_buffer: int = 0  # prefill's local request buffer ptr
        self._pk_staging_buffer: int = 0  # decode's local staging buffer ptr
        self._pk_completion_signal: int = 0  # decode's local completion signal ptr
        # IPC-mapped pointers to the other side's buffers
        self._pk_remote_staging_ptr: int = 0  # prefill maps decode's staging
        self._pk_remote_completion_ptr: int = 0  # prefill maps decode's completion
        self._pk_remote_signal_in_ptr: int = 0  # decode maps prefill's signal_in
        self._pk_remote_request_buffer_ptr: int = 0  # decode maps prefill's request_buf
        # IPC handle exchange state
        self._pk_handles_to_send: bytes = b""
        self._pk_handles_sent: bool = False
        self._pk_handles_received: bool = False
        # Deferred kernel launch (after engine init completes)
        self._pk_kernel_launched: bool = False
        self._pk_decode_payload: dict | None = None  # prefill stores decode's payload
        self._pk_decode_worker_ready_to_init: bool = False
        self._lserve_layer_info = self._build_lserve_layer_info()
        self._debug_events_emitted = 0
        self._request_remote_addresses: dict[str, str] = {}
        self._lserve_prefill_hidden_states: dict[str, torch.Tensor] = {}
        self._lserve_fetch_requests: dict[str, ReqMeta] = {}
        self._lserve_fetch_next_recv_seq: dict[str, int] = {}
        self._lserve_fetch_next_send_seq: dict[str, int] = {}
        self._lserve_fetch_layer_names: tuple[str, ...] = tuple(
            self._lserve_layer_info.keys()
        )
        self._lserve_decode_stats_sidecar: dict[
            tuple[str, str, int], torch.Tensor
        ] = {}
        self._lserve_score_topk_pages_by_request: dict[
            str, dict[int, set[int]]
        ] = {}
        self._lserve_layer_score_topk_pages_by_request: dict[
            str, dict[str, dict[int, list[int]]]
        ] = {}
        self._lserve_layer_score_topk_head_pages_by_request: dict[
            str, dict[str, dict[int, dict[int, list[int]]]]
        ] = {}
        self._lserve_score_topk_deferred_sent: set[tuple[str, str, str]] = set()
        self._lserve_fetch_service_thread: threading.Thread | None = None
        # Part A0 / D7: producer-side KV-block pinning until decode completes.
        # request_id -> monotonic expiry deadline. While a request is present
        # here, request_finished requests delay-free; get_finished releases it
        # (returns it in finished_sending) once decode notifies completion or
        # the deadline passes. Decode side records the ids it has already
        # notified as done so each decode worker reports its own completion.
        self._lserve_pending_send: dict[str, float] = {}
        self._lserve_decode_done_notified: set[str] = set()
        # Part B: producer-owned PK slot namespace. The same dictionaries are
        # also used on decode as a read-only cache of the slot/epoch received
        # through connector metadata.
        self._lserve_pk_slots_by_request: dict[str, tuple[int, int]] = {}
        self._lserve_pk_request_by_slot: dict[int, str] = {}
        self._lserve_pk_slot_epoch: dict[int, int] = {}
        self._lserve_pk_free_slots: list[int] = list(
            range(self.LSERVE_PK_MAX_SLOTS)
        )

        self._rank = get_world_group().rank if role == KVConnectorRole.WORKER else 0
        self._local_rank = (
            get_world_group().local_rank if role == KVConnectorRole.WORKER else 0
        )

        self.p2p_nccl_engine = (
            P2pNcclEngine(
                local_rank=self._local_rank,
                config=self._kv_transfer_config,
                hostname="",
                port_offset=self._rank,
            )
            if role == KVConnectorRole.WORKER
            else None
        )
        self._debug_log(
            "init role=%s is_producer=%s block_size=%d lserve_layers=%d "
            "kv_groups=%s lserve_group_pairs=%s",
            role,
            self.is_producer,
            self._block_size,
            len(self._lserve_layer_info),
            None if kv_cache_config is None else len(kv_cache_config.kv_cache_groups),
            None if kv_cache_config is None else kv_cache_config.lserve_group_pairs,
        )

        if (
            role == KVConnectorRole.WORKER
            and self.is_producer
            and _lserve_unified_kv_host_fetch_enabled()
            and self.p2p_nccl_engine is not None
        ):
            self._lserve_fetch_service_thread = threading.Thread(
                target=self._run_lserve_unified_kv_fetch_service,
                daemon=True,
            )
            self._lserve_fetch_service_thread.start()

    def bind_connector_metadata(
        self,
        connector_metadata: KVConnectorMetadata,
    ) -> None:
        """Bind scheduler metadata and cache P/D remote addresses for extras."""
        super().bind_connector_metadata(connector_metadata)
        if self.role != KVConnectorRole.WORKER:
            return
        if not isinstance(connector_metadata, P2pNcclConnectorMetadata):
            return

        if self.is_producer and _lserve_unified_kv_host_fetch_enabled():
            logger.info(
                "LServe Unified KV host fetch service ENABLED on producer "
                "(FETCH_MODE=%s, is_producer=%s, num_requests=%d)",
                os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host"),
                self.is_producer,
                len(connector_metadata.requests),
            )
            for request in connector_metadata.requests:
                if _lserve_unified_kv_tma_fetch_enabled():
                    self._cache_lserve_pk_slot(
                        request.request_id,
                        request.lserve_pk_slot,
                        request.lserve_pk_slot_epoch,
                    )
                self._lserve_fetch_requests[request.request_id] = request
                self._lserve_fetch_next_recv_seq.setdefault(request.request_id, 0)
                self._lserve_pending_send.setdefault(
                    request.request_id,
                    time.monotonic() + _lserve_unified_kv_send_timeout_s(),
                )
                self._pk_install_request_slot(request)
        elif self.is_producer:
            logger.warning(
                "LServe Unified KV host fetch service NOT enabled on producer "
                "(FETCH_MODE=%s, unified_kv_enabled=%s, host_fetch_enabled=%s)",
                os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host"),
                is_lserve_unified_kv_enabled(),
                _lserve_unified_kv_host_fetch_enabled(),
            )

        for request in connector_metadata.requests:
            try:
                ip, port = self.parse_request_id(request.request_id, self.is_producer)
            except ValueError:
                continue
            self._request_remote_addresses[request.request_id] = (
                ip + ":" + str(port + self._rank)
            )
            if not self.is_producer:
                self._cache_lserve_pk_slot(
                    request.request_id,
                    request.lserve_pk_slot,
                    request.lserve_pk_slot_epoch,
                )

        # Send IPC handles from prefill to decode (once, on first request)
        if (
            self.is_producer
            and self._ipc_kv_cache_handles
            and self.p2p_nccl_engine is not None
            and connector_metadata.requests
        ):
            self._send_ipc_handles_to_decode(connector_metadata.requests[0])


    def _pk_blocking_receive_handles(self) -> None:
        """Block until we receive the other side's PK IPC handles.

        Called on the prefill side. The persistent kernel MUST be running
        before decode sends any fetch requests, so we block here until
        decode's staging/completion handles arrive.
        """
        import time

        timeout_s = 120.0
        poll_interval_s = 0.1
        start = time.time()

        logger.info(
            "LServe PK: prefill waiting for decode's IPC handles "
            "(blocking, timeout=%.0fs)...",
            timeout_s,
        )

        while not self._pk_handles_received:
            self._pk_try_receive_handles()
            if self._pk_handles_received:
                break
            elapsed = time.time() - start
            if elapsed > timeout_s:
                raise RuntimeError(
                    f"LServe PK: prefill timed out waiting for decode's IPC "
                    f"handles after {elapsed:.1f}s. Decode may not have started "
                    f"or IPC handle send failed. Check decode logs."
                )
            time.sleep(poll_interval_s)

        logger.info(
            "LServe PK: prefill received decode's IPC handles after %.2fs",
            time.time() - start,
        )

    def _send_ipc_handles_to_decode(self, request: "ReqMeta") -> None:
        """Send KV cache IPC handles to decode via the existing tensor channel."""
        import pickle

        request_id = request.request_id
        remote_address = self._request_remote_addresses.get(request_id)
        if remote_address is None:
            return

        handle_payload = pickle.dumps({
            "handles": self._ipc_kv_cache_handles,
            "tensor_shapes": {
                name: tuple(t.shape)
                for name, t in self._kv_cache_raw_tensors.items()
            },
            "tensor_dtypes": {
                name: str(t.dtype)
                for name, t in self._kv_cache_raw_tensors.items()
            },
        })
        handle_tensor = torch.frombuffer(
            bytearray(handle_payload), dtype=torch.uint8
        ).clone()

        tensor_id = "__lserve_kv_ipc_handles__"
        self.p2p_nccl_engine.send_host_tensor(
            tensor_id=tensor_id,
            tensor=handle_tensor,
            remote_address=remote_address,
        )
        logger.info(
            "LServe TMA: sent %d IPC handles to decode (%d bytes payload)",
            len(self._ipc_kv_cache_handles),
            len(handle_payload),
        )
        # Clear handles so we don't re-send on subsequent requests
        self._ipc_kv_cache_handles = {}

    def _debug_log(self, message: str, *args: object) -> None:
        """Emit one bounded P2P LServe debug log message."""
        if not _p2p_lserve_debug_enabled():
            return
        if self._debug_events_emitted >= _p2p_lserve_debug_max_events():
            return
        self._debug_events_emitted += 1
        prefixed_message = "[LSERVE_PD_DEBUG] " + message
        logger.warning(prefixed_message, *args)

    def _unified_kv_debug_log(self, message: str, *args: object) -> None:
        """Emit one bounded Unified KV phase/debug log message."""
        if not (
            _lserve_unified_kv_debug_enabled()
            or _p2p_lserve_debug_enabled()
        ):
            return
        if self._debug_events_emitted >= _p2p_lserve_debug_max_events():
            return
        self._debug_events_emitted += 1
        prefixed_message = "[LSERVE_UNIFIED_KV_DEBUG] " + message
        logger.warning(prefixed_message, *args)

    def _build_lserve_layer_info(
        self,
    ) -> dict[str, LServeLayerInfo]:
        """Build logical-layer metadata for LServe dual retrieval/streaming groups."""
        if (
            self._kv_cache_config is None
            or self._kv_cache_config.lserve_group_pairs is None
        ):
            return {}

        def _get_group_layer_spec(
            group_idx: int,
            layer_name: str,
        ) -> LServeKVCacheSpec:
            """Resolve one layer spec from either uniform or projected groups."""
            group_spec = self._kv_cache_config.kv_cache_groups[group_idx].kv_cache_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                return cast(LServeKVCacheSpec, group_spec.kv_cache_specs[layer_name])
            return cast(LServeKVCacheSpec, group_spec)

        layer_info: dict[str, LServeLayerInfo] = {}
        kv_cache_groups = self._kv_cache_config.kv_cache_groups
        for (
            retrieval_gid,
            streaming_gid,
        ) in self._kv_cache_config.lserve_group_pairs.items():
            retrieval_group = kv_cache_groups[retrieval_gid]
            streaming_group = kv_cache_groups[streaming_gid]
            streaming_key_by_layer = {
                layer_name: cache_key
                for layer_name, cache_key in zip(
                    streaming_group.layer_names,
                    streaming_group.cache_keys,
                    strict=True,
                )
            }
            for layer_name in retrieval_group.layer_names:
                layer_info[layer_name] = (
                    retrieval_gid,
                    streaming_gid,
                    streaming_key_by_layer[layer_name],
                    _get_group_layer_spec(retrieval_gid, layer_name),
                    _get_group_layer_spec(streaming_gid, layer_name),
                )
        if _p2p_lserve_debug_enabled():
            logger.warning(
                "[LSERVE_PD_DEBUG] built lserve layer info layers=%d "
                "group_pairs=%s sample_layers=%s",
                len(layer_info),
                self._kv_cache_config.lserve_group_pairs,
                list(layer_info.keys())[:4],
            )
        return layer_info

    def _get_lserve_retrieval_group_ids(self) -> set[int]:
        """Return KV cache group IDs that hold LServe retrieval pages."""
        return {info[0] for info in self._lserve_layer_info.values()}

    def _get_lserve_group_transfer_info(
        self,
    ) -> tuple[dict[int, int], dict[int, LServeKVCacheSpec], set[int], set[int]]:
        """Return per-group byte and spec metadata for LServe transfer logs."""
        page_bytes_by_group: dict[int, int] = {}
        spec_by_group: dict[int, LServeKVCacheSpec] = {}
        retrieval_groups: set[int] = set()
        streaming_groups: set[int] = set()
        for (
            retrieval_gid,
            streaming_gid,
            _,
            retrieval_spec,
            streaming_spec,
        ) in self._lserve_layer_info.values():
            retrieval_groups.add(retrieval_gid)
            streaming_groups.add(streaming_gid)
            spec_by_group.setdefault(retrieval_gid, retrieval_spec)
            spec_by_group.setdefault(streaming_gid, streaming_spec)
            page_bytes_by_group[retrieval_gid] = (
                page_bytes_by_group.get(retrieval_gid, 0)
                + retrieval_spec.page_size_bytes
            )
            page_bytes_by_group[streaming_gid] = (
                page_bytes_by_group.get(streaming_gid, 0)
                + streaming_spec.page_size_bytes
            )
        return page_bytes_by_group, spec_by_group, retrieval_groups, streaming_groups

    def _build_lserve_pk_layer_to_group_table(self) -> list[int]:
        """Part 0 (D3): dense global-``layer_idx`` → retrieval-group map.

        The PK persistent kernel must select per-layer geometry and the
        per-request physical block table by a key that is **stable across
        AttentionGroups and known at raw-tensor-bind time** — i.e. the global
        numeric ``layer_idx`` (``extract_layer_index(layer_name)``), NOT the
        group-local ``layer_position`` (which collides across groups; see the
        plan's D3). This returns a list indexed by global ``layer_idx`` whose
        value is that layer's retrieval KV cache group id, or ``-1`` for any
        index that has no retrieval pages (e.g. a layer whose KV heads are all
        streaming, or a gap in the index range). The kernel hard-errors if it is
        ever asked to gather for a ``-1`` slot.

        The table is built from ``_lserve_layer_info`` (the authoritative
        layer_name → group mapping), so its ordering is independent of any
        metadata builder's tuple order.
        """
        from vllm.model_executor.models.utils import extract_layer_index

        if not self._lserve_layer_info:
            return []
        layer_idx_to_group: dict[int, int] = {}
        all_layer_indices: list[int] = []
        for layer_name, info in self._lserve_layer_info.items():
            retrieval_gid = info[0]
            retrieval_spec = info[3]
            layer_idx = extract_layer_index(layer_name)
            all_layer_indices.append(layer_idx)
            if retrieval_spec.num_kv_heads <= 0:
                # This layer has no retrieval pages. Leave the dense table entry
                # as -1 so the kernel can reject accidental retrieval fetches.
                continue
            if layer_idx in layer_idx_to_group:
                # Two layer_names mapping to the same global index would make the
                # kernel key ambiguous — fail loudly rather than silently pick.
                raise ValueError(
                    "LServe PK: duplicate global layer_idx "
                    f"{layer_idx} from layer_name={layer_name!r}; "
                    "global layer_idx must be unique across retrieval layers."
                )
            layer_idx_to_group[layer_idx] = retrieval_gid
        table_len = max(all_layer_indices) + 1
        table = [-1] * table_len
        for layer_idx, retrieval_gid in layer_idx_to_group.items():
            table[layer_idx] = retrieval_gid
        return table

    def _lserve_retrieval_page_table(
        self,
    ) -> dict[int, tuple[torch.Tensor, int]]:
        """Part A (D1): authoritative per-layer retrieval page geometry.

        Returns a map keyed by global ``layer_idx`` (Part 0 contract) to
        ``(raw_tensor, page_size_bytes)`` for every retrieval layer. The page
        size comes from the SAME source the correct host fetch path uses —
        ``_get_lserve_page_size_bytes`` (physical size inferred from the raw
        tensor, spec as fallback) — NOT a single ``next(iter(...))`` scalar.

        A per-layer assertion (``inferred == retrieval_spec.page_size_bytes``)
        hard-errors on mismatch: a divergence would mean padding/layout this PK
        path does not handle, and silently trusting either value would corrupt
        gathered KV. Requires raw tensors to be bound (producer side).
        """
        from vllm.model_executor.models.utils import extract_layer_index

        if not self._lserve_layer_info or not self._kv_cache_raw_tensors:
            return {}
        page_table: dict[int, tuple[torch.Tensor, int]] = {}
        for layer_name, info in self._lserve_layer_info.items():
            retrieval_spec = info[3]
            if retrieval_spec.num_kv_heads <= 0:
                continue
            raw_tensor = self._kv_cache_raw_tensors.get(layer_name)
            if raw_tensor is None:
                # Retrieval pool for this layer is the logical layer tensor.
                continue
            page_bytes = self._get_lserve_page_size_bytes(
                raw_tensor, layer_name, retrieval_spec
            )
            spec_page_bytes = retrieval_spec.page_size_bytes
            if page_bytes != spec_page_bytes:
                raise ValueError(
                    "LServe PK: retrieval page size mismatch for layer "
                    f"{layer_name!r}: inferred={page_bytes} != "
                    f"spec={spec_page_bytes}. The PK path requires the physical "
                    "page geometry to match the LServe spec exactly."
                )
            layer_idx = extract_layer_index(layer_name)
            page_table[layer_idx] = (raw_tensor, page_bytes)
        return page_table

    def _max_retrieval_page_bytes(self) -> int:
        """Return the largest retrieval page size across all retrieval layers.

        Used to size the single PK staging buffer / kernel page geometry so
        every per-layer page fits (Part A / Part C). Returns 0 if unavailable.
        """
        page_table = self._lserve_retrieval_page_table()
        if not page_table:
            return 0
        return max(page_bytes for _, page_bytes in page_table.values())

    def _build_lserve_pk_ipc_layer_inputs(
        self,
    ) -> tuple[list[torch.Tensor], list[int], list[int]]:
        """Build dense per-global-layer PK pool/page metadata for IPC init."""
        page_table = self._lserve_retrieval_page_table()
        if not page_table:
            raise RuntimeError("LServe PK: no retrieval page table is available.")
        layer_to_group = self._build_lserve_pk_layer_to_group_table()
        if not layer_to_group:
            layer_to_group = [-1]
        fallback_tensor, fallback_page_bytes = next(iter(page_table.values()))
        kv_pools: list[torch.Tensor] = []
        page_bytes_per_layer: list[int] = []
        for layer_idx in range(len(layer_to_group)):
            raw_tensor, page_bytes = page_table.get(
                layer_idx,
                (fallback_tensor, fallback_page_bytes),
            )
            kv_pools.append(raw_tensor.contiguous())
            page_bytes_per_layer.append(int(page_bytes))
        return kv_pools, page_bytes_per_layer, layer_to_group

    def _allocate_lserve_pk_slot(self, request_id: str) -> tuple[int, int]:
        """Allocate or return the stable producer PK slot for one request."""
        existing = self._lserve_pk_slots_by_request.get(request_id)
        if existing is not None:
            return existing
        if not self._lserve_pk_free_slots:
            raise RuntimeError(
                "LServe PK: no free request slots available "
                f"(max={self.LSERVE_PK_MAX_SLOTS})."
            )
        slot = self._lserve_pk_free_slots.pop(0)
        epoch = self._lserve_pk_slot_epoch.get(slot, 0) + 1
        self._lserve_pk_slot_epoch[slot] = epoch
        self._lserve_pk_slots_by_request[request_id] = (slot, epoch)
        self._lserve_pk_request_by_slot[slot] = request_id
        self._unified_kv_debug_log(
            "Part B allocated pk_slot request_id=%s slot=%d epoch=%d",
            request_id,
            slot,
            epoch,
        )
        return slot, epoch

    def _cache_lserve_pk_slot(
        self,
        request_id: str,
        slot: int | None,
        epoch: int | None,
    ) -> None:
        """Decode side: remember the producer-assigned PK slot from metadata."""
        if slot is None or epoch is None:
            return
        if not (0 <= slot < self.LSERVE_PK_MAX_SLOTS):
            raise ValueError(
                f"LServe PK: invalid pk_slot {slot} for request {request_id!r}."
            )
        if epoch <= 0:
            raise ValueError(
                "LServe PK: slot epoch must be positive for request "
                f"{request_id!r}, got {epoch}."
            )
        self._lserve_pk_slots_by_request[request_id] = (slot, epoch)
        self._lserve_pk_request_by_slot[slot] = request_id
        self._lserve_pk_slot_epoch[slot] = max(
            self._lserve_pk_slot_epoch.get(slot, 0),
            epoch,
        )

    def _release_lserve_pk_slot(self, request_id: str) -> None:
        """Release all local bookkeeping for one request's PK slot."""
        slot_epoch = self._lserve_pk_slots_by_request.pop(request_id, None)
        if slot_epoch is None:
            return
        slot, _ = slot_epoch
        if self._lserve_pk_request_by_slot.get(slot) == request_id:
            self._lserve_pk_request_by_slot.pop(slot, None)
        if self.is_producer and slot not in self._lserve_pk_free_slots:
            self._lserve_pk_free_slots.append(slot)
            self._lserve_pk_free_slots.sort()

    def _get_lserve_pk_slot_params(
        self,
        request: Any,
    ) -> tuple[int | None, int | None]:
        """Extract producer-assigned PK slot params from a decode request."""
        params = getattr(request, "kv_transfer_params", None)
        if not isinstance(params, dict):
            return None, None
        slot = params.get("lserve_pk_slot")
        epoch = params.get("lserve_pk_slot_epoch")
        if slot is None and epoch is None:
            return None, None
        if slot is None or epoch is None:
            raise ValueError(
                "LServe PK: kv_transfer_params must include both "
                "lserve_pk_slot and lserve_pk_slot_epoch."
            )
        return int(slot), int(epoch)

    def _make_lserve_pk_slot_params(
        self,
        request_id: str,
    ) -> dict[str, int] | None:
        """Build kv_transfer_params for the prefill response."""
        slot_epoch = self._lserve_pk_slots_by_request.get(request_id)
        if slot_epoch is None:
            return None
        slot, epoch = slot_epoch
        return {
            "lserve_pk_slot": slot,
            "lserve_pk_slot_epoch": epoch,
        }

    def _pk_install_request_slot(self, request: ReqMeta) -> None:
        """Install one request's prefill physical block tables into PK state."""
        if (
            not self.is_producer
            or not _lserve_unified_kv_tma_fetch_enabled()
            or request.lserve_pk_slot is None
            or request.lserve_pk_slot_epoch is None
        ):
            return
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()
            if not ext.is_initialized():
                return
            for group_idx in sorted(self._get_lserve_retrieval_group_ids()):
                block_ids = request.get_group_block_ids(group_idx)
                ext.pk_install_request_slot(
                    int(request.lserve_pk_slot),
                    int(group_idx),
                    int(request.lserve_pk_slot_epoch),
                    block_ids.to(dtype=torch.int32).contiguous(),
                )
            self._unified_kv_debug_log(
                "Part B installed pk_slot request_id=%s slot=%s epoch=%s",
                request.request_id,
                request.lserve_pk_slot,
                request.lserve_pk_slot_epoch,
            )
        except Exception:
            raise RuntimeError(
                "LServe PK: failed to install request slot for "
                f"{request.request_id!r}."
            )


    def _build_lserve_retrieval_logical_page_ids(
        self,
        block_ids: tuple[list[int], ...],
        *,
        request_id: str | None = None,
    ) -> dict[int, list[int]] | None:
        """Build selected retrieval logical pages for Unified KV transfer."""
        if not is_lserve_unified_kv_enabled() or not self._lserve_layer_info:
            return None

        selections: dict[int, list[int]] = {}
        for group_idx in self._get_lserve_retrieval_group_ids():
            if group_idx >= len(block_ids):
                continue
            num_logical_pages = len(block_ids[group_idx])
            score_pages = None
            if request_id and get_unified_kv_warm_policy() == "score_topk":
                score_pages = read_lserve_score_topk_reserve_pages(
                    request_id,
                    group_idx,
                    num_logical_pages,
                )
            selections[group_idx] = (
                score_pages
                if score_pages is not None
                else select_lserve_unified_kv_warm_pages(num_logical_pages)
            )
        return selections or None

    def record_lserve_score_topk_pages(
        self,
        *,
        request_id: str,
        group_idx: int,
        logical_page_ids: list[int],
        layer_name: str | None = None,
        logical_page_ids_by_head: dict[int, list[int]] | None = None,
    ) -> None:
        """Record score-topk selected pages and persist per-layer pages."""
        if not logical_page_ids:
            return
        groups = self._lserve_score_topk_pages_by_request.setdefault(request_id, {})
        pages = groups.setdefault(group_idx, set())
        pages.update(int(page_id) for page_id in logical_page_ids if page_id >= 0)
        serializable_groups = {
            gid: sorted(group_pages)
            for gid, group_pages in groups.items()
        }
        layers: dict[str, dict[int, list[int]]] | None = None
        layer_head_groups: dict[str, dict[int, dict[int, list[int]]]] | None = None
        if layer_name is not None:
            layer_groups_by_request = (
                self._lserve_layer_score_topk_pages_by_request.setdefault(
                    request_id,
                    {},
                )
            )
            layer_groups = layer_groups_by_request.setdefault(layer_name, {})
            layer_groups[group_idx] = sorted({
                int(page_id) for page_id in logical_page_ids if page_id >= 0
            })
            layers = layer_groups_by_request
            if logical_page_ids_by_head:
                head_groups_by_request = (
                    self._lserve_layer_score_topk_head_pages_by_request.setdefault(
                        request_id,
                        {},
                    )
                )
                layer_head_group = head_groups_by_request.setdefault(layer_name, {})
                layer_head_group[group_idx] = {
                    int(head_idx): sorted({
                        int(page_id)
                        for page_id in head_page_ids
                        if page_id >= 0
                    })
                    for head_idx, head_page_ids in logical_page_ids_by_head.items()
                }
                layer_head_groups = head_groups_by_request
        append_lserve_score_topk_warm_pages(
            request_id,
            serializable_groups,
            layers=layers,
            layer_head_groups=layer_head_groups,
        )
        self._unified_kv_debug_log(
            "score_topk pages request_id=%s layer=%s group=%d pages=%s union=%s",
            request_id,
            layer_name,
            group_idx,
            logical_page_ids[:16],
            sorted(pages)[:16],
        )

    def _summarize_lserve_selected_logical_pages(
        self,
        request: ReqMeta,
        retrieval_groups: set[int],
    ) -> dict[int, list[int]]:
        """Return compact selected retrieval logical-page summaries."""
        summaries: dict[int, list[int]] = {}
        for group_idx in sorted(retrieval_groups):
            logical_page_ids = request.get_lserve_retrieval_logical_page_ids(
                group_idx
            )
            if logical_page_ids is None:
                continue
            summaries[group_idx] = [
                int(page_id)
                for page_id in logical_page_ids[:8].detach().cpu().tolist()
            ]
        return summaries

    def _log_lserve_phase0_request_plan(self, request: ReqMeta) -> None:
        """Log per-request LServe KV residency and transfer byte estimates."""
        if not self._lserve_layer_info:
            return
        if not (
            _lserve_unified_kv_debug_enabled()
            or _p2p_lserve_debug_enabled()
        ):
            return

        (
            page_bytes_by_group,
            spec_by_group,
            retrieval_groups,
            streaming_groups,
        ) = self._get_lserve_group_transfer_info()
        retrieval_logical_pages = 0
        retrieval_local_pages = 0
        retrieval_transfer_pages = 0
        retrieval_full_bytes = 0
        retrieval_transfer_bytes = 0
        for group_idx in retrieval_groups:
            block_ids = request.get_group_block_ids(group_idx)
            logical_pages = len(block_ids)
            local_pages = int((block_ids != LSERVE_REMOTE_BLOCK_ID).sum().item())
            spec = spec_by_group[group_idx]
            transfer_pages = len(
                request.get_lserve_transfer_block_ids(group_idx, spec)
            )
            group_page_bytes = page_bytes_by_group[group_idx]
            retrieval_logical_pages += logical_pages
            retrieval_local_pages += local_pages
            retrieval_transfer_pages += transfer_pages
            retrieval_full_bytes += logical_pages * group_page_bytes
            retrieval_transfer_bytes += transfer_pages * group_page_bytes

        streaming_physical_pages = 0
        streaming_transfer_pages = 0
        streaming_transfer_bytes = 0
        for group_idx in streaming_groups:
            block_ids = request.get_group_block_ids(group_idx)
            physical_pages = len(block_ids)
            group_page_bytes = page_bytes_by_group[group_idx]
            streaming_physical_pages += physical_pages
            streaming_transfer_pages += physical_pages
            streaming_transfer_bytes += physical_pages * group_page_bytes

        retrieval_remote_pages = max(
            0,
            retrieval_logical_pages - retrieval_local_pages,
        )
        selected_summary = self._summarize_lserve_selected_logical_pages(
            request,
            retrieval_groups,
        )
        self._unified_kv_debug_log(
            "phase0 request_plan role=%s producer=%s request_id=%s "
            "prompt_tokens=%d external_tokens=%s retrieval_logical_pages=%d "
            "retrieval_local_pages=%d retrieval_remote_pages=%d "
            "retrieval_transfer_pages=%d retrieval_full_bytes=%d "
            "retrieval_transfer_bytes=%d streaming_physical_pages=%d "
            "streaming_transfer_pages=%d streaming_transfer_bytes=%d "
            "selected_retrieval_pages=%s",
            self.role,
            self.is_producer,
            request.request_id,
            request.num_tokens,
            request.num_external_tokens,
            retrieval_logical_pages,
            retrieval_local_pages,
            retrieval_remote_pages,
            retrieval_transfer_pages,
            retrieval_full_bytes,
            retrieval_transfer_bytes,
            streaming_physical_pages,
            streaming_transfer_pages,
            streaming_transfer_bytes,
            selected_summary,
        )

    def _log_lserve_phase0_metadata(self, metadata: P2pNcclConnectorMetadata) -> None:
        """Log Phase 0 request-plan summaries for connector metadata."""
        if not (
            _lserve_unified_kv_debug_enabled()
            or _p2p_lserve_debug_enabled()
        ):
            return
        for request in metadata.requests:
            self._log_lserve_phase0_request_plan(request)

    def _make_lserve_fetch_request_tensor_id(
        self,
        request_id: str,
        fetch_seq: int,
    ) -> str:
        """Return the tensor id used for one Unified KV fetch request."""
        return f"{request_id}#{LSERVE_UNIFIED_KV_FETCH_REQ_KEY}#{fetch_seq}"

    def _make_lserve_fetch_response_tensor_id(
        self,
        request_id: str,
        fetch_seq: int,
    ) -> str:
        """Return the tensor id used for one Unified KV fetch response."""
        return f"{request_id}#{LSERVE_UNIFIED_KV_FETCH_RESP_KEY}#{fetch_seq}"

    def _make_lserve_decode_done_tensor_id(self, request_id: str) -> str:
        """Return the tensor id for the decode→prefill completion notification.

        Part A0 / D7: decode sends this once per worker when a Unified-KV
        request finishes generating, telling the producer it is safe to release
        the pinned KV blocks for that request.
        """
        return f"{request_id}#{LSERVE_UNIFIED_KV_DECODE_DONE_KEY}"

    def _send_lserve_decode_done(self, request_id: str) -> None:
        """Decode side: notify the producer that this request is fully decoded."""
        if self.p2p_nccl_engine is None or self.is_producer:
            return
        if request_id in self._lserve_decode_done_notified:
            return
        remote_address = self._get_cached_remote_address(request_id)
        if remote_address is None:
            return
        tensor_id = self._make_lserve_decode_done_tensor_id(request_id)
        # Payload content is irrelevant; presence of the tensor is the signal.
        notify = torch.ones(1, dtype=torch.int32)
        sent = self.p2p_nccl_engine.send_host_tensor(
            tensor_id=tensor_id,
            tensor=notify,
            remote_address=remote_address,
        )
        if sent:
            self._lserve_decode_done_notified.add(request_id)
            self._unified_kv_debug_log(
                "A0 decode sent done request_id=%s remote=%s",
                request_id,
                remote_address,
            )
        else:
            logger.warning(
                "LServe A0: failed to send decode-done notification for "
                "request %s to %s; producer will release on timeout if no "
                "notification arrives.",
                request_id,
                remote_address,
            )

    def _release_lserve_pending_send(self) -> set[str]:
        """Producer side: release pinned requests whose decode is done or timed out.

        Returns the set of request_ids whose KV blocks may now be freed (to be
        surfaced in get_finished's finished_sending). Releasing also drops the
        request's ReqMeta snapshot and (future) PK slot.
        """
        if not self._lserve_pending_send:
            return set()
        released: set[str] = set()
        now = time.monotonic()
        for request_id, expire in list(self._lserve_pending_send.items()):
            done = False
            if self.p2p_nccl_engine is not None:
                tensor_id = self._make_lserve_decode_done_tensor_id(request_id)
                if self.p2p_nccl_engine.pop_recv_tensor(tensor_id) is not None:
                    done = True
            timed_out = now >= expire
            if done or timed_out:
                released.add(request_id)
                self._lserve_pending_send.pop(request_id, None)
                if timed_out and not done:
                    logger.warning(
                        "LServe A0: releasing pinned KV for request %s on "
                        "timeout (decode-done not received within %.0fs).",
                        request_id,
                        _lserve_unified_kv_send_timeout_s(),
                    )
                else:
                    self._unified_kv_debug_log(
                        "A0 producer release request_id=%s (decode done)",
                        request_id,
                    )
        return released

    def _drop_lserve_request_state(self, request_id: str) -> None:
        """Drop all producer-side per-request Unified-KV state for a request."""
        self._release_lserve_pk_slot(request_id)
        self._request_remote_addresses.pop(request_id, None)
        self._lserve_fetch_requests.pop(request_id, None)
        self._lserve_fetch_next_recv_seq.pop(request_id, None)
        self._lserve_fetch_next_send_seq.pop(request_id, None)
        self._lserve_decode_done_notified.discard(request_id)

    def _make_lserve_stats_tensor_id(
        self,
        request_id: str,
        layer_name: str,
        group_idx: int,
    ) -> str:
        """Return the tensor id used for initial compact retrieval stats."""
        return (
            f"{request_id}#{layer_name}#{LSERVE_UNIFIED_KV_STATS_TENSOR_KEY}"
            f"#{group_idx}"
        )

    def _should_transfer_lserve_page_stats(
        self,
        request: ReqMeta,
        group_idx: int,
        kv_cache_spec: LServeKVCacheSpec,
    ) -> bool:
        """Return whether initial transfer should include compact stats.

        Stats sidecar is needed by decode selector regardless of fetch mode
        (host or tma). The selector always reads stats from the sidecar for
        remote pages.
        """
        return (
            is_lserve_unified_kv_enabled()
            and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
            in ("host", "tma")
            and kv_cache_spec.cache_mode == "retrieval"
            and kv_cache_spec.minmax_stats_bytes > 0
            and len(request.get_group_block_ids(group_idx)) > 0
        )

    def _get_lserve_fetch_layer_ordinal(self, layer_name: str) -> int:
        """Return the stable service-protocol ordinal for a LServe layer."""
        try:
            return self._lserve_fetch_layer_names.index(layer_name)
        except ValueError as exc:
            raise ValueError(
                f"Unknown LServe layer for Unified KV fetch: {layer_name}"
            ) from exc

    def _decode_lserve_fetch_request(
        self,
        request_tensor: torch.Tensor,
    ) -> tuple[int, int, str, int, list[int]]:
        """Decode one host-orchestrated Unified KV fetch request tensor."""
        values = request_tensor.detach().to(device="cpu", dtype=torch.int64).tolist()
        if len(values) < 4:
            raise ValueError(f"Unified KV fetch request is too short: {values}")
        fetch_seq = int(values[0])
        if len(values) >= 5 and int(values[1]) == LSERVE_UNIFIED_KV_FETCH_KIND_PAGE:
            fetch_kind = int(values[1])
            layer_ordinal = int(values[2])
            group_idx = int(values[3])
            num_pages = int(values[4])
            page_start = 5
        elif len(values) >= 5 and int(values[1]) != LSERVE_UNIFIED_KV_FETCH_KIND_PAGE:
            raise ValueError(
                "Unified KV stats fetch requests are no longer supported; "
                f"got fetch_kind={int(values[1])}."
            )
        else:
            fetch_kind = LSERVE_UNIFIED_KV_FETCH_KIND_PAGE
            layer_ordinal = int(values[1])
            group_idx = int(values[2])
            num_pages = int(values[3])
            page_start = 4
        if layer_ordinal < 0 or layer_ordinal >= len(self._lserve_fetch_layer_names):
            raise ValueError(
                f"Unified KV fetch layer ordinal out of range: {layer_ordinal}"
            )
        if num_pages < 0 or len(values) < page_start + num_pages:
            raise ValueError(
                f"Unified KV fetch page count mismatch: num_pages={num_pages}, "
                f"values={values}"
            )
        layer_name = self._lserve_fetch_layer_names[layer_ordinal]
        logical_page_ids = [
            int(page_id)
            for page_id in values[page_start : page_start + num_pages]
        ]
        return fetch_seq, fetch_kind, layer_name, group_idx, logical_page_ids

    def _gather_lserve_page_slices(
        self,
        raw_tensor: torch.Tensor,
        page_size_bytes: int,
        block_ids: torch.Tensor,
        *,
        slice_start: int,
        slice_bytes: int,
    ) -> torch.Tensor | None:
        """Gather a byte slice from each selected LServe raw page."""
        if (
            page_size_bytes == 0
            or len(block_ids) == 0
            or slice_bytes <= 0
            or slice_start < 0
            or slice_start + slice_bytes > page_size_bytes
        ):
            return None
        pages = raw_tensor.view(-1, page_size_bytes)
        gathered = pages.index_select(
            0, block_ids.to(device=pages.device, dtype=torch.long)
        )
        return gathered[:, slice_start : slice_start + slice_bytes].contiguous()

    def _handle_lserve_unified_kv_fetch_request(
        self,
        request_id: str,
        request_tensor: torch.Tensor,
    ) -> None:
        """Gather requested prefill KV pages and send them back to decode."""
        if self.p2p_nccl_engine is None:
            return
        request = self._lserve_fetch_requests.get(request_id)
        if request is None:
            self._unified_kv_debug_log(
                "phase3 fetch service missing request metadata request_id=%s",
                request_id,
            )
            return

        try:
            fetch_seq, fetch_kind, layer_name, group_idx, logical_page_ids = (
                self._decode_lserve_fetch_request(request_tensor)
            )
        except ValueError as exc:
            logger.warning(
                "Invalid LServe Unified KV fetch request request_id=%s error=%s",
                request_id,
                exc,
            )
            return

        layer_info = self._lserve_layer_info.get(layer_name)
        if layer_info is None:
            logger.warning(
                "Unified KV fetch requested non-LServe layer request_id=%s "
                "layer=%s",
                request_id,
                layer_name,
            )
            return
        retrieval_gid, _, _, retrieval_spec, _ = layer_info
        if group_idx != retrieval_gid:
            logger.warning(
                "Unified KV fetch group mismatch request_id=%s layer=%s "
                "requested_group=%d retrieval_group=%d",
                request_id,
                layer_name,
                group_idx,
                retrieval_gid,
            )
            return

        raw_tensor = self._kv_cache_raw_tensors.get(layer_name)
        if raw_tensor is None:
            logger.warning(
                "Unified KV fetch missing prefill raw tensor request_id=%s "
                "layer=%s",
                request_id,
                layer_name,
            )
            return

        remote_address = self._get_cached_remote_address(request_id)
        if remote_address is None:
            logger.warning(
                "Unified KV fetch missing decode remote address request_id=%s",
                request_id,
            )
            return

        source_block_ids = request.get_group_block_ids(group_idx)
        valid_logical_pages = [
            logical_page_id
            for logical_page_id in logical_page_ids
            if 0 <= logical_page_id < len(source_block_ids)
        ]
        if not valid_logical_pages:
            page_tensor = torch.empty(
                (0, 0),
                dtype=raw_tensor.dtype,
                device=raw_tensor.device,
            )
        else:
            index = torch.tensor(valid_logical_pages, dtype=torch.long)
            block_ids = source_block_ids.index_select(0, index)
            page_size_bytes = self._get_lserve_page_size_bytes(
                raw_tensor,
                layer_name,
                retrieval_spec,
            )
            page_tensor = self._gather_lserve_pages(
                raw_tensor,
                page_size_bytes,
                block_ids,
            )
            if page_tensor is None:
                page_tensor = torch.empty(
                    (0, page_size_bytes),
                    dtype=raw_tensor.dtype,
                    device=raw_tensor.device,
                )

        response_tensor_id = self._make_lserve_fetch_response_tensor_id(
            request_id,
            fetch_seq,
        )
        self._unified_kv_debug_log(
            "phase3 fetch response request_id=%s fetch_seq=%d layer=%s "
            "kind=%d group=%d logical_pages=%s response_shape=%s remote=%s",
            request_id,
            fetch_seq,
            layer_name,
            fetch_kind,
            group_idx,
            valid_logical_pages[:8],
            tuple(page_tensor.shape),
            remote_address,
        )
        sent = self.p2p_nccl_engine.send_tensor_sync_now(
            response_tensor_id,
            page_tensor,
            remote_address,
        )
        if not sent:
            logger.warning(
                "Unified KV fetch failed to send response request_id=%s "
                "fetch_seq=%d layer=%s",
                request_id,
                fetch_seq,
                layer_name,
            )

    def _run_lserve_unified_kv_fetch_service(self) -> None:
        """Poll decode fetch requests and serve missing retrieval KV pages."""
        assert self.p2p_nccl_engine is not None
        poll_s = _lserve_unified_kv_service_poll_s()
        self._unified_kv_debug_log(
            "phase3 fetch service start poll_s=%.6f",
            poll_s,
        )
        while True:
            served = False
            for request_id in list(self._lserve_fetch_requests):
                fetch_seq = self._lserve_fetch_next_recv_seq.get(request_id, 0)
                tensor_id = self._make_lserve_fetch_request_tensor_id(
                    request_id,
                    fetch_seq,
                )
                request_tensor = self.p2p_nccl_engine.pop_recv_tensor(tensor_id)
                if request_tensor is None:
                    continue
                served = True
                self._lserve_fetch_next_recv_seq[request_id] = fetch_seq + 1
                self._handle_lserve_unified_kv_fetch_request(
                    request_id,
                    request_tensor,
                )
            if not served:
                time.sleep(poll_s)

    def fetch_lserve_remote_pages(
        self,
        *,
        request_id: str,
        layer_name: str,
        group_idx: int,
        logical_page_ids: list[int],
        target_block_ids: torch.Tensor,
        raw_tensor: torch.Tensor,
        kv_cache_spec: LServeKVCacheSpec,
    ) -> bool:
        """Fetch remote retrieval pages from prefill and scatter into decode.

        The caller owns decode-side block allocation and passes the physical
        target block ids for the fetched pages. This method only transports and
        scatters page bytes.
        """
        if len(target_block_ids) != len(logical_page_ids):
            raise ValueError(
                "target_block_ids must match logical_page_ids length for "
                "Unified KV fetch."
            )
        page_tensor = self.request_lserve_remote_pages(
            request_id=request_id,
            layer_name=layer_name,
            group_idx=group_idx,
            logical_page_ids=logical_page_ids,
        )
        if page_tensor is None:
            return False
        page_size_bytes = self._get_lserve_page_size_bytes(
            raw_tensor,
            layer_name,
            kv_cache_spec,
        )
        self._scatter_lserve_pages(
            raw_tensor,
            page_size_bytes,
            target_block_ids,
            page_tensor,
            request_id=request_id,
            tensor_key=layer_name,
        )
        return True

    def request_lserve_remote_pages(
        self,
        *,
        request_id: str,
        layer_name: str,
        group_idx: int,
        logical_page_ids: list[int],
    ) -> torch.Tensor | None:
        """Fetch remote retrieval page bytes without assigning decode blocks."""
        return self._request_lserve_remote_payload(
            request_id=request_id,
            layer_name=layer_name,
            group_idx=group_idx,
            logical_page_ids=logical_page_ids,
            fetch_kind=LSERVE_UNIFIED_KV_FETCH_KIND_PAGE,
        )

    def get_lserve_decode_page_stats(
        self,
        *,
        request_id: str,
        layer_name: str,
        group_idx: int,
        logical_page_ids: list[int],
    ) -> torch.Tensor | None:
        """Return compact decode-resident stats for selected logical pages."""
        stats = self._lserve_decode_stats_sidecar.get(
            (request_id, layer_name, group_idx)
        )
        if stats is None:
            return None
        if not logical_page_ids:
            return torch.empty(
                (0, int(stats.shape[1]) if stats.ndim == 2 else 0),
                dtype=stats.dtype,
                device=stats.device,
            )
        if stats.ndim != 2:
            logger.warning(
                "Invalid LServe stats sidecar rank request_id=%s layer=%s "
                "group=%d shape=%s",
                request_id,
                layer_name,
                group_idx,
                tuple(stats.shape),
            )
            return None
        if any(page_id < 0 or page_id >= int(stats.shape[0])
               for page_id in logical_page_ids):
            logger.warning(
                "LServe stats sidecar page index out of range request_id=%s "
                "layer=%s group=%d pages=%s stats_shape=%s",
                request_id,
                layer_name,
                group_idx,
                logical_page_ids[:8],
                tuple(stats.shape),
            )
            return None
        index = torch.tensor(
            logical_page_ids,
            dtype=torch.long,
            device=stats.device,
        )
        return stats.index_select(0, index).contiguous()

    def get_lserve_decode_all_page_stats(
        self,
        *,
        request_id: str,
        layer_name: str,
        group_idx: int,
    ) -> torch.Tensor | None:
        """Return the compact decode-resident stats tensor for all pages."""
        return self._lserve_decode_stats_sidecar.get(
            (request_id, layer_name, group_idx)
        )

    def _request_lserve_remote_payload(
        self,
        *,
        request_id: str,
        layer_name: str,
        group_idx: int,
        logical_page_ids: list[int],
        fetch_kind: int,
    ) -> torch.Tensor | None:
        """Fetch one Unified KV payload kind from the prefill worker."""
        if (
            self.is_producer
            or self.p2p_nccl_engine is None
            or not _lserve_unified_kv_host_fetch_enabled()
        ):
            logger.warning(
                "LServe fetch rejected: is_producer=%s, engine=%s, "
                "host_fetch_enabled=%s, FETCH_MODE=%s",
                self.is_producer,
                self.p2p_nccl_engine is not None,
                _lserve_unified_kv_host_fetch_enabled(),
                os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host"),
            )
            return None
        if not logical_page_ids:
            return torch.empty(
                (0, 0),
                dtype=torch.uint8,
                device=self.p2p_nccl_engine.device,
            )

        remote_address = self._get_cached_remote_address(request_id)
        if remote_address is None:
            logger.warning(
                "Unified KV decode fetch missing prefill address request_id=%s",
                request_id,
            )
            return None

        fetch_seq = self._lserve_fetch_next_send_seq.get(request_id, 0)
        self._lserve_fetch_next_send_seq[request_id] = fetch_seq + 1
        layer_ordinal = self._get_lserve_fetch_layer_ordinal(layer_name)
        request_values = [
            fetch_seq,
            fetch_kind,
            layer_ordinal,
            group_idx,
            len(logical_page_ids),
            *logical_page_ids,
        ]
        request_tensor = torch.tensor(
            request_values,
            dtype=torch.int64,
            device=self.p2p_nccl_engine.device,
        )
        request_tensor_id = self._make_lserve_fetch_request_tensor_id(
            request_id,
            fetch_seq,
        )
        response_tensor_id = self._make_lserve_fetch_response_tensor_id(
            request_id,
            fetch_seq,
        )
        self._unified_kv_debug_log(
            "phase3 fetch request request_id=%s fetch_seq=%d layer=%s "
            "kind=%d group=%d logical_pages=%s remote=%s",
            request_id,
            fetch_seq,
            layer_name,
            fetch_kind,
            group_idx,
            logical_page_ids[:8],
            remote_address,
        )
        sent = self.p2p_nccl_engine.send_host_tensor(
            request_tensor_id,
            request_tensor,
            remote_address,
        )
        if not sent:
            logger.warning(
                "Unified KV decode fetch failed to send request request_id=%s "
                "fetch_seq=%d layer=%s",
                request_id,
                fetch_seq,
                layer_name,
            )
            return None
        page_tensor = self.p2p_nccl_engine.recv_tensor(
            response_tensor_id,
            remote_address,
            timeout_s=_lserve_unified_kv_fetch_recv_timeout_s(),
        )
        if page_tensor is None:
            logger.warning(
                "Unified KV decode fetch response timeout request_id=%s "
                "fetch_seq=%d layer=%s",
                request_id,
                fetch_seq,
                layer_name,
            )
            return None
        return page_tensor

    def bind_kv_cache_raw_tensors(
        self,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
    ) -> None:
        """Bind raw KV tensors so the connector can access allocate-only groups."""
        self._kv_cache_raw_tensors = kv_cache_raw_tensors
        self._debug_log(
            "bind raw tensors count=%d sample=%s",
            len(kv_cache_raw_tensors),
            {
                key: (tuple(tensor.shape), tensor.dtype, tensor.device)
                for key, tensor in list(kv_cache_raw_tensors.items())[:4]
            },
        )
        # Export IPC handles on producer (prefill) side for TMA fetch
        if (
            self.is_producer
            and is_lserve_unified_kv_enabled()
            and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
            == "tma"
        ):
            self._export_kv_cache_ipc_handles()

        # Persistent kernel: allocate buffers + exchange IPC handles + launch
        # Both sides do this simultaneously during engine init (no request needed).
        if (
            is_lserve_unified_kv_enabled()
            and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
            == "tma"
            and self.p2p_nccl_engine is not None
        ):
            self._pk_allocate_buffers()
            self._pk_exchange_and_launch()

    def _export_kv_cache_ipc_handles(self) -> None:
        """Export CUDA IPC handles for all KV cache raw tensors.

        Stores handles in self._ipc_kv_cache_handles for later transmission
        to the decode worker. Only called on producer (prefill) side.

        NOTE: This may fail for PyTorch caching-allocator managed tensors
        (cudaIpcGetMemHandle requires a base allocation pointer). If it fails,
        we skip gracefully — the persistent kernel path does not need this
        (prefill reads its own pool locally).
        """
        import ctypes
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        lib = CudaRTLibrary()
        handles: dict[str, bytes] = {}
        skipped = 0
        for layer_name, tensor in self._kv_cache_raw_tensors.items():
            if not tensor.is_cuda:
                continue
            ptr = ctypes.c_void_p(tensor.data_ptr())
            try:
                handle = lib.cudaIpcGetMemHandle(ptr)
                handles[layer_name] = bytes(handle)
            except RuntimeError:
                skipped += 1
                # PyTorch caching allocator sub-allocations can't export IPC
                # This is expected — persistent kernel path doesn't need this
                continue

        self._ipc_kv_cache_handles = handles
        if skipped > 0:
            logger.info(
                "LServe TMA: exported %d CUDA IPC handles, skipped %d "
                "(PyTorch caching allocator — not IPC-exportable). "
                "Persistent kernel path will be used instead.",
                len(handles), skipped,
            )
        else:
            logger.info(
                "LServe TMA: exported %d CUDA IPC handles for KV cache tensors",
                len(handles),
            )

    # ------------------------------------------------------------------
    # Persistent Kernel: buffer allocation + bidirectional IPC exchange
    # ------------------------------------------------------------------

    PK_MAX_MISS_PAGES = 4096
    # Conservative fallback only; normally sized from ext.get_request_buffer_bytes().
    PK_REQUEST_BUFFER_SLOTS = PK_MAX_MISS_PAGES * 2 + 1024
    PK_SIGNAL_SLOTS = 8  # tag, layer_idx, batch_size, etc.
    PK_IPC_TENSOR_ID_PREFILL = "__lserve_pk_ipc_prefill__"
    PK_IPC_TENSOR_ID_DECODE = "__lserve_pk_ipc_decode__"

    def _pk_allocate_buffers(self) -> None:
        """Allocate persistent kernel shared buffers via cudaMalloc.

        Uses cudaMalloc (not PyTorch caching allocator) so each allocation
        gets a distinct IPC handle. Each side allocates ONE contiguous buffer
        and communicates sub-buffer offsets to the other side.

        Called from bind_kv_cache_raw_tensors when FETCH_MODE=tma.
        - Prefill allocates: [signal_in | request_buffer] in one allocation
        - Decode allocates: [staging_buffer | completion_signal] in one allocation
        """
        import ctypes
        import pickle
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        lib = CudaRTLibrary()
        lib.cudaSetDevice(self._local_rank)

        # Alignment for sub-buffer offsets (256 bytes)
        ALIGN = 256

        if self.is_producer:
            # Prefill: signal_in (int32[SIGNAL_SLOTS]) + request_buffer (int32[REQ_SLOTS])
            signal_in_bytes = self.PK_SIGNAL_SLOTS * 4
            from vllm.v1.attention.backends.lserve_tma_fetch import (
                _load_extension,
            )
            request_buffer_bytes = int(
                _load_extension().get_request_buffer_bytes()
            )
            signal_in_offset = 0
            request_buffer_offset = ((signal_in_bytes + ALIGN - 1) // ALIGN) * ALIGN
            alloc_size = request_buffer_offset + request_buffer_bytes

            alloc_ptr = lib.cudaMalloc(alloc_size)
            base_ptr = alloc_ptr.value
            lib.cudaMemset(ctypes.c_void_p(base_ptr), 0, alloc_size)

            # Store raw pointers for local access
            self._pk_signal_in = base_ptr + signal_in_offset
            self._pk_request_buffer = base_ptr + request_buffer_offset

            # Export single IPC handle for the whole allocation
            handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
            payload = pickle.dumps({
                "handle": bytes(handle),
                "signal_in_offset": signal_in_offset,
                "request_buffer_offset": request_buffer_offset,
                "signal_in_bytes": signal_in_bytes,
                "request_buffer_bytes": request_buffer_bytes,
                "alloc_size": alloc_size,
            })
            self._pk_handles_to_send = payload
            logger.info(
                "LServe PK: prefill cudaMalloc %d bytes on cuda:%d "
                "(signal_in@%d, request_buffer@%d), IPC handle exported",
                alloc_size,
                self._local_rank,
                signal_in_offset,
                request_buffer_offset,
            )
        else:
            # Decode: staging_buffer (int8[MAX_MISS * page_size]) + completion_signal (int32[SIGNAL_SLOTS])
            page_size_bytes = self._pk_infer_page_size()
            if page_size_bytes <= 0:
                logger.warning(
                    "LServe PK: cannot determine page size, "
                    "skipping staging buffer allocation"
                )
                return

            staging_bytes = self.PK_MAX_MISS_PAGES * page_size_bytes
            completion_bytes = self.PK_SIGNAL_SLOTS * 4
            staging_offset = 0
            completion_offset = ((staging_bytes + ALIGN - 1) // ALIGN) * ALIGN
            alloc_size = completion_offset + completion_bytes

            alloc_ptr = lib.cudaMalloc(alloc_size)
            base_ptr = alloc_ptr.value
            lib.cudaMemset(ctypes.c_void_p(base_ptr), 0, alloc_size)

            # Store raw pointers for local access
            self._pk_staging_buffer = base_ptr + staging_offset
            self._pk_completion_signal = base_ptr + completion_offset

            # Export single IPC handle
            handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
            payload = pickle.dumps({
                "handle": bytes(handle),
                "staging_offset": staging_offset,
                "completion_signal_offset": completion_offset,
                "staging_bytes": staging_bytes,
                "completion_signal_bytes": completion_bytes,
                "page_size_bytes": page_size_bytes,
                "max_page_bytes": page_size_bytes,
                "max_miss_pages": self.PK_MAX_MISS_PAGES,
                "alloc_size": alloc_size,
            })
            self._pk_handles_to_send = payload
            page_table = self._lserve_retrieval_page_table()
            per_layer_bytes = sorted(
                {pb for _, pb in page_table.values()}
            ) if page_table else []
            logger.info(
                "LServe PK: decode cudaMalloc %d bytes (%.1f MB) on cuda:%d "
                "(staging@%d [%d pages × %d B max-over-layers], completion@%d), "
                "per_layer_page_bytes=%s, IPC handle exported",
                alloc_size,
                alloc_size / (1024 * 1024),
                self._local_rank,
                staging_offset,
                self.PK_MAX_MISS_PAGES,
                page_size_bytes,
                completion_offset,
                per_layer_bytes,
            )

    def _pk_get_peer_address(self) -> str:
        """Compute the peer's ZMQ address from KV transfer config.

        In a 2-node P/D setup:
        - Prefill (kv_rank=0) → peer is decode at kv_port+1
        - Decode  (kv_rank=1) → peer is prefill at kv_port-1
        Uses http_ip from extra_config (same node for IPC).
        """
        cfg = self._kv_transfer_config
        my_port = int(cfg.kv_port)
        peer_port = my_port + 1 if self.is_producer else my_port - 1
        # Use the same IP as our own ZMQ engine (both on same node for IPC)
        ip = cfg.get_from_extra_config("http_ip", "")
        if not ip:
            from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_engine import get_ip
            ip = get_ip()
        return f"{ip}:{peer_port}"

    def _pk_exchange_and_launch(self) -> None:
        """Exchange PK IPC handles with peer and launch persistent kernel.

        Called during engine init (bind_kv_cache_raw_tensors). Both sides
        execute this simultaneously:
          1. Send our handles to peer's known ZMQ address
          2. Block-wait for peer's handles
          3. Launch kernel (prefill) or init worker (decode)

        After kernel launch, patches torch.cuda.synchronize to use stream-level
        sync (persistent kernel runs forever on its own stream — device-level
        sync would hang).
        """
        peer_address = self._pk_get_peer_address()
        peer_store_mode = _lserve_tma_fetch_peer_store_mode()
        logger.info(
            "LServe PK: starting IPC exchange with peer at %s "
            "(is_producer=%s, peer_store_mode=%s)",
            peer_address,
            self.is_producer,
            peer_store_mode,
        )

        # Step 1: Send our handles to the peer
        self._pk_send_handles(peer_address)

        # Step 2: Block-wait for peer's handles
        self._pk_blocking_receive_handles()

        # Step 3: Launch kernel / init worker
        if self.is_producer and self._pk_decode_payload is not None:
            self._pk_kernel_launched = self._pk_launch_prefill_kernel(
                self._pk_decode_payload
            )
        elif not self.is_producer and self._pk_decode_worker_ready_to_init:
            self._pk_init_decode_worker()
            self._pk_kernel_launched = True

        # No need to patch torch.cuda.synchronize — PK runs in its own
        # CUDA context, so cudaDeviceSynchronize in main context won't hang.

        logger.info(
            "LServe PK: IPC exchange complete — persistent kernel ready=%s "
            "(is_producer=%s)",
            self._pk_kernel_launched,
            self.is_producer,
        )

    def _pk_infer_page_size(self) -> int:
        """Infer the PK staging page size in bytes.

        Part A (D1): use the **maximum retrieval page size across all retrieval
        layers** (per-layer geometry, authoritative source) so the single
        staging buffer fits every layer's page. Falls back to the legacy
        first-tensor ``numel // num_blocks`` scalar only when LServe layer info
        / raw tensors are unavailable (with a warning), since that scalar is the
        original bug source (it silently picked one layer's page size as global).
        """
        max_page_bytes = self._max_retrieval_page_bytes()
        if max_page_bytes > 0:
            return max_page_bytes

        num_blocks = (
            self._kv_cache_config.num_blocks if self._kv_cache_config else 0
        )
        if num_blocks <= 0:
            return 0
        # Legacy last-resort fallback (NOT per-layer correct): first raw tensor.
        for tensor in self._kv_cache_raw_tensors.values():
            if tensor.is_cuda and tensor.numel() > 0:
                page_elems = tensor.numel() // num_blocks
                page_bytes = page_elems * tensor.element_size()
                logger.warning(
                    "LServe PK: falling back to first-tensor page size %d "
                    "(LServe per-layer page table unavailable); this is NOT "
                    "per-layer correct.",
                    page_bytes,
                )
                return page_bytes
        return 0

    def _pk_send_handles(self, remote_address: str) -> None:
        """Send our persistent kernel IPC handles to the other side."""
        if self._pk_handles_sent or not self._pk_handles_to_send:
            return
        if self.p2p_nccl_engine is None:
            return

        tensor_id = (
            self.PK_IPC_TENSOR_ID_PREFILL
            if self.is_producer
            else self.PK_IPC_TENSOR_ID_DECODE
        )
        handle_tensor = torch.frombuffer(
            bytearray(self._pk_handles_to_send), dtype=torch.uint8
        ).clone()

        self.p2p_nccl_engine.send_host_tensor(
            tensor_id=tensor_id,
            tensor=handle_tensor,
            remote_address=remote_address,
        )
        self._pk_handles_sent = True
        logger.info(
            "LServe PK: sent %s IPC handles to %s (%d bytes, tensor_id=%s)",
            "prefill" if self.is_producer else "decode",
            "decode" if self.is_producer else "prefill",
            len(self._pk_handles_to_send),
            tensor_id,
        )

    def _pk_try_receive_handles(self) -> None:
        """Try to receive persistent kernel IPC handles from the other side.

        Payload format: single IPC handle (for cudaMalloc allocation) + offsets.
        """
        if self._pk_handles_received:
            return
        if self.p2p_nccl_engine is None:
            return

        import pickle
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        # We receive the opposite side's tensor_id
        tensor_id = (
            self.PK_IPC_TENSOR_ID_DECODE
            if self.is_producer
            else self.PK_IPC_TENSOR_ID_PREFILL
        )
        handle_tensor = self.p2p_nccl_engine.pop_recv_tensor(tensor_id)
        if handle_tensor is None:
            return

        try:
            payload_bytes = bytes(handle_tensor.cpu().numpy().tobytes())
            payload = pickle.loads(payload_bytes)
            lib = CudaRTLibrary()

            # Open the single IPC handle → get base pointer
            handle = cudaIpcMemHandle_t.from_buffer_copy(payload["handle"])
            base_ptr_c = lib.cudaIpcOpenMemHandle(handle)
            base_ptr = base_ptr_c.value

            if self.is_producer:
                # Prefill receives decode's [staging | completion] allocation
                staging_offset = payload["staging_offset"]
                completion_offset = payload["completion_signal_offset"]
                self._pk_remote_staging_ptr = base_ptr + staging_offset
                self._pk_remote_completion_ptr = base_ptr + completion_offset
                self._pk_handles_received = True

                logger.info(
                    "LServe PK: prefill opened decode's IPC handle — "
                    "base=0x%x, staging_ptr=0x%x (offset=%d), "
                    "completion_ptr=0x%x (offset=%d), "
                    "staging=%d bytes, page_size=%d, max_miss=%d",
                    base_ptr,
                    self._pk_remote_staging_ptr,
                    staging_offset,
                    self._pk_remote_completion_ptr,
                    completion_offset,
                    payload.get("staging_bytes", 0),
                    payload.get("page_size_bytes", 0),
                    payload.get("max_miss_pages", 0),
                )

                # Validate: write a pattern to decode's staging via IPC
                self._pk_validate_ipc_write(
                    ptr=self._pk_remote_staging_ptr,
                    name="staging_buffer",
                    pattern_value=0xAB,
                    num_bytes=64,
                )
                # Store payload for deferred kernel launch
                # (cannot launch here — would hang cudaDeviceSynchronize)
                self._pk_decode_payload = payload
            else:
                # Decode receives prefill's [signal_in | request_buffer] allocation
                signal_in_offset = payload["signal_in_offset"]
                request_buffer_offset = payload["request_buffer_offset"]
                self._pk_remote_signal_in_ptr = base_ptr + signal_in_offset
                self._pk_remote_request_buffer_ptr = (
                    base_ptr + request_buffer_offset
                )
                self._pk_handles_received = True

                logger.info(
                    "LServe PK: decode opened prefill's IPC handle — "
                    "base=0x%x, signal_in_ptr=0x%x (offset=%d), "
                    "request_buffer_ptr=0x%x (offset=%d), "
                    "signal_bytes=%d, request_bytes=%d",
                    base_ptr,
                    self._pk_remote_signal_in_ptr,
                    signal_in_offset,
                    self._pk_remote_request_buffer_ptr,
                    request_buffer_offset,
                    payload.get("signal_in_bytes", 0),
                    payload.get("request_buffer_bytes", 0),
                )

                # Validate: write a pattern to prefill's signal_in via IPC
                self._pk_validate_ipc_write(
                    ptr=self._pk_remote_signal_in_ptr,
                    name="signal_in",
                    pattern_value=0xCD,
                    num_bytes=min(32, payload.get("signal_in_bytes", 32)),
                )
                # Defer decode worker init (same as prefill — avoid cudaDeviceSynchronize hang)
                self._pk_decode_worker_ready_to_init = True

        except Exception:
            logger.warning(
                "LServe PK: failed to open received IPC handles",
                exc_info=True,
            )

    def _pk_validate_ipc_write(
        self,
        ptr: int,
        name: str,
        pattern_value: int,
        num_bytes: int,
    ) -> None:
        """Validate IPC mapping by writing a pattern and reading it back.

        Writes pattern_value bytes to the IPC-mapped pointer, then reads
        back and verifies. This proves cross-process GPU memory access works.
        """
        import ctypes

        if ptr == 0:
            logger.warning("LServe PK: validate %s skipped (ptr=0)", name)
            return

        try:
            # Allocate a small source buffer with the pattern
            device = f"cuda:{self._local_rank}"
            src = torch.full(
                (num_bytes,), pattern_value, dtype=torch.uint8, device=device
            )
            # Write pattern to IPC-mapped pointer via cudaMemcpy
            cuda_rt = ctypes.CDLL("libcudart.so")
            cuda_memcpy = cuda_rt.cudaMemcpy
            cuda_memcpy.restype = ctypes.c_int
            cuda_memcpy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            # cudaMemcpyDeviceToDevice = 3
            ret = cuda_memcpy(
                ctypes.c_void_p(ptr),
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_size_t(num_bytes),
                ctypes.c_int(3),
            )
            if ret != 0:
                logger.error(
                    "LServe PK: IPC write to %s FAILED (cudaMemcpy ret=%d)",
                    name, ret,
                )
                return

            # Read back from the same IPC-mapped pointer to verify
            dst = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
            ret = cuda_memcpy(
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(num_bytes),
                ctypes.c_int(3),
            )
            if ret != 0:
                logger.error(
                    "LServe PK: IPC readback from %s FAILED (cudaMemcpy ret=%d)",
                    name, ret,
                )
                return

            torch.cuda.synchronize()
            # Verify pattern
            expected = torch.full(
                (num_bytes,), pattern_value, dtype=torch.uint8, device=device
            )
            if torch.equal(dst, expected):
                logger.info(
                    "LServe PK: IPC validation PASSED for %s — "
                    "wrote 0x%02X × %d bytes, readback matches ✓",
                    name, pattern_value, num_bytes,
                )
            else:
                mismatch = (dst != expected).sum().item()
                logger.error(
                    "LServe PK: IPC validation FAILED for %s — "
                    "%d/%d bytes mismatch!",
                    name, mismatch, num_bytes,
                )
        except Exception:
            logger.warning(
                "LServe PK: IPC validation exception for %s",
                name,
                exc_info=True,
            )

    def _pk_validate_local_buffer(self) -> None:
        """Check if the other side wrote to our local buffer (optional).

        Called after IPC handles have been exchanged and validated.
        The other side writes a pattern to our buffer via IPC;
        we read it locally to confirm cross-process visibility.
        """
        import ctypes

        device = f"cuda:{self._local_rank}"
        cuda_rt = ctypes.CDLL("libcudart.so")
        cuda_memcpy = cuda_rt.cudaMemcpy
        cuda_memcpy.restype = ctypes.c_int
        cuda_memcpy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ]

        if self.is_producer and self._pk_signal_in:
            # Read signal_in (raw ptr) into a temp tensor
            torch.cuda.synchronize()
            tmp = torch.zeros(self.PK_SIGNAL_SLOTS, dtype=torch.int32, device=device)
            cuda_memcpy(
                ctypes.c_void_p(tmp.data_ptr()),
                ctypes.c_void_p(self._pk_signal_in),
                ctypes.c_size_t(self.PK_SIGNAL_SLOTS * 4),
                ctypes.c_int(3),
            )
            torch.cuda.synchronize()
            val = tmp.cpu().tolist()
            if any(v != 0 for v in val):
                logger.info(
                    "LServe PK: prefill local signal_in modified by decode: %s ✓",
                    val[:4],
                )
            else:
                logger.info(
                    "LServe PK: prefill local signal_in not yet modified "
                    "(decode may not have written yet)"
                )
        elif not self.is_producer and self._pk_staging_buffer:
            # Read staging (raw ptr) into a temp tensor
            torch.cuda.synchronize()
            tmp = torch.zeros(64, dtype=torch.uint8, device=device)
            cuda_memcpy(
                ctypes.c_void_p(tmp.data_ptr()),
                ctypes.c_void_p(self._pk_staging_buffer),
                ctypes.c_size_t(64),
                ctypes.c_int(3),
            )
            torch.cuda.synchronize()
            first_bytes = tmp.cpu().tolist()
            if any(v != 0 for v in first_bytes):
                logger.info(
                    "LServe PK: decode local staging_buffer modified by "
                    "prefill: first 8 bytes = %s ✓",
                    first_bytes[:8],
                )
            else:
                logger.info(
                    "LServe PK: decode local staging_buffer not yet modified "
                    "(prefill may not have written yet)"
                )

    def _pk_launch_prefill_kernel(self, decode_payload: dict) -> bool:
        """Launch persistent kernel on prefill after receiving decode's IPC handles."""
        try:
            peer_store_mode = _lserve_tma_fetch_peer_store_mode()
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()

            try:
                kv_pools, page_bytes_per_layer, layer_to_group = (
                    self._build_lserve_pk_ipc_layer_inputs()
                )
            except RuntimeError:
                logger.warning("LServe PK: no retrieval page table, skipping kernel launch")
                return False

            num_blocks = (
                self._kv_cache_config.num_blocks if self._kv_cache_config else 0
            )
            if num_blocks <= 0:
                logger.warning("LServe PK: num_blocks unknown, skipping kernel launch")
                return False

            for layer_idx, raw_tensor in enumerate(kv_pools):
                if not raw_tensor.is_cuda:
                    logger.warning(
                        "LServe PK: KV pool for layer %d is not on CUDA, "
                        "skipping kernel launch",
                        layer_idx,
                    )
                    return False
            max_page_bytes = max(page_bytes_per_layer)

            # Fallback table remains for unsupported/non-resident-table modes.
            max_pages = min(num_blocks, 8192)
            fallback_tensor = kv_pools[0]
            block_table = torch.arange(
                max_pages, dtype=torch.int32, device=fallback_tensor.device
            ).unsqueeze(0)  # [1, max_pages]

            max_miss_pages = decode_payload.get("max_miss_pages", self.PK_MAX_MISS_PAGES)
            layer_to_group_tensor = torch.tensor(
                layer_to_group,
                dtype=torch.int32,
                device=fallback_tensor.device,
            ).contiguous()
            page_bytes_tensor = torch.tensor(
                page_bytes_per_layer,
                dtype=torch.int32,
                device=fallback_tensor.device,
            ).contiguous()

            ext.init_prefill_worker_ipc(
                kv_pools,
                page_bytes_tensor,
                block_table,
                self._pk_remote_staging_ptr,
                self._pk_remote_completion_ptr,
                self._pk_signal_in,
                self._pk_request_buffer,
                max_miss_pages,
                layer_to_group_tensor,
                4,   # num_sms
                128, # block_threads
            )
            for request in list(self._lserve_fetch_requests.values()):
                self._pk_install_request_slot(request)
            logger.info(
                "LServe PK: persistent kernel LAUNCHED on prefill GPU "
                "(layers=%d, page_bytes=%s, max_page_bytes=%d, max_pages=%d, "
                "layer_to_group=%s, peer_store_mode=%s)",
                len(kv_pools),
                page_bytes_per_layer,
                max_page_bytes,
                max_pages,
                layer_to_group,
                peer_store_mode,
            )
            return True
        except Exception:
            logger.warning(
                "LServe PK: failed to launch persistent kernel on prefill",
                exc_info=True,
            )
            return False

    def _pk_init_decode_worker(self) -> None:
        """Initialize decode-side kernel worker after receiving prefill's IPC handles."""
        try:
            peer_store_mode = _lserve_tma_fetch_peer_store_mode()
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()

            ext.init_decode_worker_ipc(
                self._pk_remote_signal_in_ptr,
                self._pk_remote_request_buffer_ptr,
                self._pk_staging_buffer,
                self._pk_completion_signal,
                self._local_rank,
            )
            logger.info(
                "LServe PK: decode worker INITIALIZED "
                "(signal=0x%x, request=0x%x, staging=0x%x, completion=0x%x, "
                "peer_store_mode=%s)",
                self._pk_remote_signal_in_ptr,
                self._pk_remote_request_buffer_ptr,
                self._pk_staging_buffer,
                self._pk_completion_signal,
                peer_store_mode,
            )
        except Exception:
            logger.warning(
                "LServe PK: failed to initialize decode worker",
                exc_info=True,
            )

    def is_pk_ready(self) -> bool:
        """Return True if the persistent kernel worker is ready on this side."""
        return self._pk_kernel_launched

    def get_pk_staging_ptr(self) -> int:
        """Return decode's local staging buffer pointer (for pointer table)."""
        return self._pk_staging_buffer

    def get_pk_page_size_bytes(self) -> int:
        """Return the page size used by the persistent kernel staging buffer."""
        return self._pk_infer_page_size()

    def get_lserve_pk_page_bytes_for_layer(self, layer_idx: int) -> int | None:
        """Return physical retrieval page bytes for one global layer index."""
        entry = self._lserve_retrieval_page_table().get(layer_idx)
        if entry is None:
            return None
        return entry[1]


    def get_ipc_kv_cache_handles(self) -> dict[str, bytes]:
        """Return exported IPC handles (for transmission to decode)."""
        return self._ipc_kv_cache_handles

    def open_ipc_kv_cache_handles(
        self, handles: dict[str, bytes]
    ) -> dict[str, int]:
        """Open received IPC handles and return mapped device pointers.

        Called on decode (consumer) side after receiving handles from prefill.

        Returns dict[layer_name → mapped device pointer as int].
        """
        import ctypes
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()
        mapped_ptrs: dict[str, int] = {}
        for layer_name, handle_bytes in handles.items():
            handle = cudaIpcMemHandle_t.from_buffer_copy(handle_bytes)
            ptr = lib.cudaIpcOpenMemHandle(handle)
            mapped_ptrs[layer_name] = ptr.value

        self._ipc_mapped_kv_ptrs = mapped_ptrs
        logger.info(
            "LServe TMA: opened %d CUDA IPC handles, mapped pointers ready",
            len(mapped_ptrs),
        )
        return mapped_ptrs

    def get_ipc_mapped_kv_ptrs(self) -> dict[str, int]:
        """Return opened IPC-mapped device pointers (decode side).

        Returns dict[layer_name → device pointer as int].
        Empty if IPC handles have not been received/opened yet.
        """
        return self._ipc_mapped_kv_ptrs

    def get_prefill_block_ids_for_request(
        self, request_id: str, group_idx: int
    ) -> torch.Tensor | None:
        """Return prefill's physical block IDs for a request and group.

        On the decode side, this gives the physical block indices in prefill's
        KV pool for a given request. Combined with the IPC-mapped pointer, decode
        can directly read any page from prefill's pool.

        Returns None if the request is not tracked.
        """
        req_meta = self._lserve_fetch_requests.get(request_id)
        if req_meta is None:
            return None
        return req_meta.get_group_block_ids(group_idx)

    def get_lserve_pk_slot_for_request(
        self, request_id: str
    ) -> tuple[int, int] | None:
        """Return the cached producer PK slot and epoch for one request."""
        return self._lserve_pk_slots_by_request.get(request_id)

    def _try_receive_ipc_handles(self, request_id: str) -> None:
        """Try to receive and open IPC handles from prefill (non-blocking)."""
        import pickle

        if self.p2p_nccl_engine is None:
            return

        tensor_id = "__lserve_kv_ipc_handles__"
        handle_tensor = self.p2p_nccl_engine.pop_recv_tensor(tensor_id)
        if handle_tensor is None:
            # Not arrived yet — will try on next request
            logger.debug("LServe TMA: IPC handles not yet received for %s", request_id)
            return

        try:
            handle_bytes = bytes(handle_tensor.cpu().numpy().tobytes())
            payload = pickle.loads(handle_bytes)
            handles = payload["handles"]
            tensor_shapes = payload.get("tensor_shapes", {})
            tensor_dtypes = payload.get("tensor_dtypes", {})

            mapped_ptrs = self.open_ipc_kv_cache_handles(handles)
            logger.info(
                "LServe TMA: successfully received and opened %d IPC handles. "
                "Shapes: %s",
                len(mapped_ptrs),
                {k: tensor_shapes.get(k) for k in list(mapped_ptrs.keys())[:3]},
            )
        except Exception:
            logger.warning(
                "LServe TMA: failed to open IPC handles",
                exc_info=True,
            )

    def _gather_lserve_pages(
        self,
        raw_tensor: torch.Tensor,
        page_size_bytes: int,
        block_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """Gather LServe raw pages into a compact page-major tensor."""
        if page_size_bytes == 0 or len(block_ids) == 0:
            return None
        pages = raw_tensor.view(-1, page_size_bytes)
        gathered = pages.index_select(
            0, block_ids.to(device=pages.device, dtype=torch.long)
        ).contiguous()
        self._debug_log(
            "gather pages raw_shape=%s raw_dtype=%s raw_device=%s "
            "page_size=%d pages_shape=%s block_ids=%s gathered_shape=%s "
            "checksum=%s",
            tuple(raw_tensor.shape),
            raw_tensor.dtype,
            raw_tensor.device,
            page_size_bytes,
            tuple(pages.shape),
            _summarize_block_ids(block_ids),
            tuple(gathered.shape),
            _debug_tensor_checksum(gathered),
        )
        return gathered

    def _scatter_lserve_pages(
        self,
        raw_tensor: torch.Tensor,
        page_size_bytes: int,
        block_ids: torch.Tensor,
        page_tensor: torch.Tensor,
        *,
        request_id: str,
        tensor_key: str,
    ) -> None:
        """Scatter received LServe raw pages back into the page buffer."""
        if page_size_bytes == 0 or len(block_ids) == 0:
            return
        pages = raw_tensor.view(-1, page_size_bytes)
        target_block_ids = block_ids.to(device=pages.device, dtype=torch.long)
        num_blocks = page_tensor.shape[0]
        if len(target_block_ids) != num_blocks:
            logger.warning(
                "P2P LServe page mismatch request_id=%s tensor_key=%s "
                "block_ids=%d recv_pages=%d",
                request_id,
                tensor_key,
                len(target_block_ids),
                num_blocks,
            )
        self._debug_log(
            "scatter pages request_id=%s tensor_key=%s raw_shape=%s raw_dtype=%s "
            "raw_device=%s page_size=%d pages_shape=%s target_block_ids=%s "
            "recv_shape=%s recv_dtype=%s checksum=%s",
            request_id,
            tensor_key,
            tuple(raw_tensor.shape),
            raw_tensor.dtype,
            raw_tensor.device,
            page_size_bytes,
            tuple(pages.shape),
            _summarize_block_ids(block_ids),
            tuple(page_tensor.shape),
            page_tensor.dtype,
            _debug_tensor_checksum(page_tensor),
        )
        pages[target_block_ids[:num_blocks], ...] = page_tensor

    def _debug_log_lserve_last_block_stats_after_scatter(
        self,
        *,
        request: ReqMeta,
        tensor_key: str,
        kv_cache_spec: LServeKVCacheSpec,
        block_ids: torch.Tensor,
        page_tensor: torch.Tensor,
    ) -> None:
        """Log last-block LServe page metadata after a consumer scatter.

        This debug path intentionally mirrors the selector-side pointer math.
        It records whether the current LServe mode actually allocates min/max
        stats; in pure-dense mode those bytes are absent, so reading the same
        offset as FP16 would just reinterpret normal K/V payload bytes.
        """
        if not _p2p_lserve_debug_enabled():
            return
        if kv_cache_spec.cache_mode != "retrieval" or kv_cache_spec.num_kv_heads == 0:
            return
        if page_tensor.numel() == 0 or len(block_ids) == 0:
            return

        copied_blocks = int(page_tensor.shape[0])
        meta_tokens = max(0, request.num_tokens)
        external_tokens = request.num_external_tokens
        reference_tokens = (
            external_tokens
            if external_tokens is not None and external_tokens > 0
            else meta_tokens
        )
        if reference_tokens <= 0:
            return

        logical_last_block = (reference_tokens - 1) // kv_cache_spec.block_size
        page_row = min(logical_last_block, copied_blocks - 1)
        physical_block_id = int(block_ids[page_row].item())
        valid_tokens_in_last_block = (
            (reference_tokens - 1) % kv_cache_spec.block_size
        ) + 1

        stats_present = kv_cache_spec.minmax_stats_bytes > 0
        if not stats_present:
            self._debug_log(
                "last block stats skipped request_id=%s tensor_key=%s "
                "cache_mode=%s sparse_decode_mode=%s stats_present=%s "
                "meta_tokens=%d external_tokens=%s copied_blocks=%d "
                "logical_last_block=%d page_row=%d physical_block_id=%d "
                "valid_tokens_in_last_block=%d page_shape=%s",
                request.request_id,
                tensor_key,
                kv_cache_spec.cache_mode,
                kv_cache_spec.sparse_decode_mode,
                stats_present,
                meta_tokens,
                external_tokens,
                copied_blocks,
                logical_last_block,
                page_row,
                physical_block_id,
                valid_tokens_in_last_block,
                tuple(page_tensor.shape),
            )
            return

        size_per_token = _lserve_kv_token_bytes(kv_cache_spec)
        half_bytes = np.dtype(np.float16).itemsize
        zeros_multiplier = 2
        scale_region_bytes = (
            kv_cache_spec.block_size
            * kv_cache_spec.num_kv_heads
            * zeros_multiplier
            * half_bytes
        )
        sub_chunks_per_block = kv_cache_spec.sub_chunk_per_block
        stats_stride_bytes = (
            kv_cache_spec.num_kv_heads * kv_cache_spec.head_dim * half_bytes
        )
        stats_region_bytes = sub_chunks_per_block * stats_stride_bytes
        stats_offset = (
            kv_cache_spec.block_size * size_per_token
            + scale_region_bytes
        )
        stats_total_bytes = 2 * stats_region_bytes
        page_bytes = page_tensor[page_row].detach().contiguous().cpu().numpy().tobytes()
        if stats_offset + stats_total_bytes > len(page_bytes):
            self._debug_log(
                "last block stats out_of_page request_id=%s tensor_key=%s "
                "stats_offset=%d stats_total_bytes=%d page_bytes=%d "
                "meta_tokens=%d external_tokens=%s logical_last_block=%d "
                "page_row=%d physical_block_id=%d",
                request.request_id,
                tensor_key,
                stats_offset,
                stats_total_bytes,
                len(page_bytes),
                meta_tokens,
                external_tokens,
                logical_last_block,
                page_row,
                physical_block_id,
            )
            return

        stats = np.frombuffer(
            page_bytes[stats_offset: stats_offset + stats_total_bytes],
            dtype=np.float16,
        ).astype(np.float32)
        nan_count = int(np.isnan(stats).sum())
        inf_count = int(np.isinf(stats).sum())
        finite_count = int(np.isfinite(stats).sum())
        self._debug_log(
            "last block stats request_id=%s tensor_key=%s stats_present=%s "
            "meta_tokens=%d external_tokens=%s copied_blocks=%d "
            "logical_last_block=%d page_row=%d physical_block_id=%d "
            "valid_tokens_in_last_block=%d stats_offset=%d stats_values=%d "
            "nan=%d inf=%d finite=%d sample=%s",
            request.request_id,
            tensor_key,
            stats_present,
            meta_tokens,
            external_tokens,
            copied_blocks,
            logical_last_block,
            page_row,
            physical_block_id,
            valid_tokens_in_last_block,
            stats_offset,
            stats.size,
            nan_count,
            inf_count,
            finite_count,
            stats[:8].tolist(),
        )

    def _get_lserve_page_size_bytes(
        self,
        raw_tensor: torch.Tensor,
        tensor_key: str,
        fallback_spec: LServeKVCacheSpec,
    ) -> int:
        """Infer one physical page size from the actual raw tensor allocation."""
        num_blocks = self._kv_cache_config.num_blocks if self._kv_cache_config else 0
        if num_blocks > 0 and raw_tensor.numel() % num_blocks == 0:
            page_size = raw_tensor.numel() // num_blocks
            self._debug_log(
                "page size inferred tensor_key=%s numel=%d num_blocks=%d "
                "page_size=%d spec_page_size=%d real_spec_page_size=%d "
                "cache_mode=%s num_heads=%d sparse_decode_mode=%s",
                tensor_key,
                raw_tensor.numel(),
                num_blocks,
                page_size,
                fallback_spec.page_size_bytes,
                fallback_spec.real_page_size_bytes,
                fallback_spec.cache_mode,
                fallback_spec.num_kv_heads,
                fallback_spec.sparse_decode_mode,
            )
            return page_size
        logger.warning(
            "P2P LServe falling back to spec page size for tensor_key=%s "
            "numel=%d num_blocks=%d spec_page_size=%d",
            tensor_key,
            raw_tensor.numel(),
            num_blocks,
            fallback_spec.page_size_bytes,
        )
        return fallback_spec.page_size_bytes

    def _get_lserve_transfer_tensors(
        self,
        layer_name: str,
        kv_layer: torch.Tensor | None,
    ) -> tuple[
        tuple[torch.Tensor | None, int, LServeKVCacheSpec, str],
        tuple[torch.Tensor | None, int, LServeKVCacheSpec, str],
    ] | None:
        """Resolve retrieval/streaming raw tensors for one LServe logical layer."""
        layer_info = self._lserve_layer_info.get(layer_name)
        if layer_info is None:
            return None

        (
            retrieval_gid,
            streaming_gid,
            streaming_cache_key,
            retrieval_spec,
            streaming_spec,
        ) = layer_info
        retrieval_tensor = kv_layer
        streaming_tensor = self._kv_cache_raw_tensors.get(streaming_cache_key)
        return (
            (retrieval_tensor, retrieval_gid, retrieval_spec, layer_name),
            (streaming_tensor, streaming_gid, streaming_spec, streaming_cache_key),
        )

    # ==============================
    # Worker-side methods
    # ==============================

    def _get_cached_remote_address(self, request_id: str) -> str | None:
        """Return cached remote P2P address for one request if available."""
        remote_address = self._request_remote_addresses.get(request_id)
        if remote_address is not None:
            return remote_address
        try:
            ip, port = self.parse_request_id(request_id, self.is_producer)
        except ValueError:
            return None
        remote_address = ip + ":" + str(port + self._rank)
        self._request_remote_addresses[request_id] = remote_address
        return remote_address

    def send_lserve_prefill_hidden_states(
        self,
        req_hidden_states: dict[str, torch.Tensor],
    ) -> None:
        """Queue final prompt hidden states as request-scoped P2P payloads.

        LServe P/D uses the prefill-side final prompt hidden row to sample the
        first generated token on the decode worker. Treat this row like an
        auxiliary KV-transfer payload: enqueue it for the request and let the
        consumer receive it through connector-managed state, instead of forcing
        a global drain of every outstanding P2P tensor.
        """
        if not self.is_producer or self.p2p_nccl_engine is None:
            return

        for request_id, hidden_state in req_hidden_states.items():
            remote_address = self._get_cached_remote_address(request_id)
            if remote_address is None:
                logger.warning(
                    "P2P producer cannot send LServe prefill hidden; "
                    "missing remote address request_id=%s",
                    request_id,
                )
                continue
            tensor_id = request_id + "#" + LSERVE_PREFILL_HIDDEN_TENSOR_KEY
            # PUT_ASYNC sends from a background thread. Clone the runner-owned
            # hidden row before queueing so later forwards cannot overwrite it.
            hidden_state = hidden_state.detach().clone().contiguous()
            # The clone is enqueued on the model runner's current stream, while
            # P2P sends use a dedicated send stream. Record readiness explicitly
            # so correctness does not depend on debug logging synchronizing CUDA.
            ready_event = None
            if hidden_state.is_cuda:
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(hidden_state.device))
            if _lserve_hidden_debug_enabled():
                finite, max_value, min_value, mean_value, norm_value = (
                    _debug_tensor_stats(hidden_state)
                )
                logger.warning(
                    "[LSERVE_HIDDEN_DEBUG] producer request_id=%s "
                    "shape=%s dtype=%s finite=%s max=%.6f min=%.6f "
                    "mean=%.6f norm=%.6f",
                    request_id,
                    tuple(hidden_state.shape),
                    hidden_state.dtype,
                    finite,
                    max_value,
                    min_value,
                    mean_value,
                    norm_value,
                )
            self._debug_log(
                "producer send prefill hidden request_id=%s remote=%s "
                "shape=%s dtype=%s checksum=%s",
                request_id,
                remote_address,
                tuple(hidden_state.shape),
                hidden_state.dtype,
                _debug_tensor_checksum(hidden_state),
            )
            self.p2p_nccl_engine.send_tensor(
                tensor_id,
                hidden_state,
                remote_address,
                ready_event=ready_event,
            )

    def recv_lserve_prefill_hidden_states(
        self,
        request_ids: list[str],
    ) -> dict[str, torch.Tensor]:
        """Return final prompt hidden states on decode workers.

        Hidden states are normally received during start_load_kv() and cached
        until model_runner substitutes them before first-token logits. This
        method also keeps a direct-recv fallback for unusual schedules where the
        hidden row was not prefetched.
        """
        if self.is_producer or self.p2p_nccl_engine is None:
            return {}

        hidden_states: dict[str, torch.Tensor] = {}
        for request_id in request_ids:
            cached_hidden = self._lserve_prefill_hidden_states.pop(request_id, None)
            if cached_hidden is not None:
                hidden_states[request_id] = cached_hidden
                continue

            remote_address = self._get_cached_remote_address(request_id)
            if remote_address is None:
                logger.warning(
                    "P2P consumer cannot receive LServe prefill hidden; "
                    "missing remote address request_id=%s",
                    request_id,
                )
                continue
            tensor_id = request_id + "#" + LSERVE_PREFILL_HIDDEN_TENSOR_KEY
            timeout_s = _lserve_prefill_hidden_recv_timeout_s()
            hidden_state = self.p2p_nccl_engine.recv_tensor(
                tensor_id,
                remote_address,
                timeout_s=timeout_s,
            )
            if hidden_state is None:
                logger.warning(
                    "P2P consumer did not receive LServe prefill hidden "
                    "request_id=%s tensor_id=%s remote=%s timeout_s=%s",
                    request_id,
                    tensor_id,
                    remote_address,
                    timeout_s,
                )
                continue
            self._debug_log(
                "consumer recv prefill hidden request_id=%s remote=%s "
                "shape=%s dtype=%s checksum=%s",
                request_id,
                remote_address,
                tuple(hidden_state.shape),
                hidden_state.dtype,
                _debug_tensor_checksum(hidden_state),
            )
            hidden_states[request_id] = hidden_state
        return hidden_states

    def _prefetch_lserve_prefill_hidden_state(
        self,
        request_id: str,
        remote_address: str,
    ) -> None:
        """Receive and cache one request's final prefill hidden state."""
        if (
            self.is_producer
            or self.p2p_nccl_engine is None
            or not self._lserve_layer_info
            or request_id in self._lserve_prefill_hidden_states
        ):
            return

        tensor_id = request_id + "#" + LSERVE_PREFILL_HIDDEN_TENSOR_KEY
        timeout_s = _lserve_prefill_hidden_recv_timeout_s()
        hidden_state = self.p2p_nccl_engine.recv_tensor(
            tensor_id,
            remote_address,
            timeout_s=timeout_s,
        )
        if hidden_state is None:
            logger.warning(
                "P2P consumer did not prefetch LServe prefill hidden "
                "request_id=%s tensor_id=%s remote=%s timeout_s=%s",
                request_id,
                tensor_id,
                remote_address,
                timeout_s,
            )
            return

        self._debug_log(
            "consumer prefetched prefill hidden request_id=%s remote=%s "
            "shape=%s dtype=%s checksum=%s",
            request_id,
            remote_address,
            tuple(hidden_state.shape),
            hidden_state.dtype,
            _debug_tensor_checksum(hidden_state),
        )
        self._lserve_prefill_hidden_states[request_id] = hidden_state

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.
        """

        # Only consumer/decode loads KV Cache
        if self.is_producer:
            return

        assert self.p2p_nccl_engine is not None

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        def inject_kv_into_layer(
            layer: torch.Tensor,
            kv_cache: torch.Tensor,
            block_ids: torch.Tensor,
            request_id: str,
        ) -> None:
            """
            Inject KV cache data into a given attention layer tensor.

            This function updates `layer` in-place with values from `kv_cache`,
            handling different backend layouts:
              - MLA (Multi-Linear Attention) or FlashInfer: KV tensors are
                indexed along the first dimension.
              - FlashAttention: KV tensors are indexed along the second
                dimension.

            If the number of provided block IDs does not match the number of KV
            blocks, only the overlapping portion is updated, and a warning is
            logged.

            Args:
                layer (torch.Tensor): The attention layer KV tensor to update.
                kv_cache (torch.Tensor): The KV cache tensor to inject.
                block_ids (torch.Tensor): Indices of the blocks to update.
                request_id (str): Request identifier used for logging.

            Returns:
                None. The function modifies `layer` in-place.
            """
            if (
                isinstance(attn_metadata, MLACommonMetadata) or layer.shape[1] == 2
            ):  # MLA or FlashInfer
                num_block = kv_cache.shape[0]
                self.check_tensors_except_dim(layer, kv_cache, 0)
                if len(block_ids) == num_block:
                    layer[block_ids, ...] = kv_cache
                else:
                    layer[block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "🚧kv_cache does not match, block_ids:%d, "
                        "num_block:%d, request_id:%s",
                        len(block_ids),
                        num_block,
                        request_id,
                    )

            elif layer.shape[0] == 2:  # FlashAttention
                num_block = kv_cache.shape[1]
                self.check_tensors_except_dim(layer, kv_cache, 1)
                if len(block_ids) == num_block:
                    layer[:, block_ids, ...] = kv_cache
                else:
                    layer[:, block_ids[:num_block], ...] = kv_cache
                    logger.warning(
                        "🚧kv_cache does not match, block_ids:%d, "
                        "num_block:%d, request_id:%s",
                        len(block_ids),
                        num_block,
                        request_id,
                    )

        def inject_lserve_kv(
            layer_name: str,
            request: ReqMeta,
            remote_address: str,
        ) -> None:
            """Receive and scatter retrieval/streaming raw pages for one layer."""
            layer_module = forward_context.no_compile_layers[layer_name]
            kv_cache = getattr(layer_module, "kv_cache", None)
            transfer_tensors = self._get_lserve_transfer_tensors(layer_name, kv_cache)
            if transfer_tensors is None:
                return

            for raw_tensor, group_idx, kv_cache_spec, tensor_key in transfer_tensors:
                if raw_tensor is None:
                    logger.warning(
                        "P2P consumer missing LServe raw tensor request_id=%s "
                        "layer=%s tensor_key=%s",
                        request.request_id,
                        layer_name,
                        tensor_key,
                    )
                    continue
                if (
                    is_lserve_unified_kv_enabled()
                    and get_unified_kv_warm_policy() == "score_topk"
                    and kv_cache_spec.cache_mode == "retrieval"
                ):
                    block_ids = self._get_lserve_score_topk_target_block_ids(
                        request,
                        layer_name,
                        group_idx,
                    )
                    logical_page_ids = None
                else:
                    block_ids = request.get_lserve_transfer_block_ids(
                        group_idx,
                        kv_cache_spec,
                    )
                    logical_page_ids = (
                        request.get_lserve_retrieval_logical_page_ids(group_idx)
                    )
                page_size_bytes = self._get_lserve_page_size_bytes(
                    raw_tensor, tensor_key, kv_cache_spec
                )
                self._debug_log(
                    "consumer recv request_id=%s remote=%s layer=%s "
                    "tensor_key=%s group=%d cache_mode=%s heads=%d "
                    "page_size=%d block_ids=%s logical_pages=%s "
                    "raw_shape=%s raw_dtype=%s",
                    request.request_id,
                    remote_address,
                    layer_name,
                    tensor_key,
                    group_idx,
                    kv_cache_spec.cache_mode,
                    kv_cache_spec.num_kv_heads,
                    page_size_bytes,
                    _summarize_block_ids(block_ids),
                    None
                    if logical_page_ids is None
                    else _summarize_block_ids(logical_page_ids),
                    tuple(raw_tensor.shape),
                    raw_tensor.dtype,
                )
                timeout_s = _lserve_kv_recv_timeout_s()
                if len(block_ids) == 0 or page_size_bytes == 0:
                    if self._should_transfer_lserve_page_stats(
                        request,
                        group_idx,
                        kv_cache_spec,
                    ):
                        stats_tensor_id = self._make_lserve_stats_tensor_id(
                            request.request_id,
                            layer_name,
                            group_idx,
                        )
                        stats_tensor = self.p2p_nccl_engine.recv_tensor(
                            stats_tensor_id,
                            remote_address,
                            timeout_s=timeout_s,
                        )
                        if stats_tensor is None:
                            logger.warning(
                                "P2P consumer missing LServe compact stats "
                                "request_id=%s tensor_id=%s layer=%s group=%d "
                                "remote=%s timeout_s=%s",
                                request.request_id,
                                stats_tensor_id,
                                layer_name,
                                group_idx,
                                remote_address,
                                timeout_s,
                            )
                            continue
                        self._lserve_decode_stats_sidecar[
                            (request.request_id, layer_name, group_idx)
                        ] = stats_tensor.contiguous()
                    continue
                tensor_id = request.request_id + "#" + tensor_key
                page_tensor = self.p2p_nccl_engine.recv_tensor(
                    tensor_id,
                    remote_address,
                    timeout_s=timeout_s,
                )
                if page_tensor is None:
                    logger.warning(
                        "P2P consumer received empty LServe pages request_id=%s "
                        "tensor_id=%s tensor_key=%s remote=%s timeout_s=%s",
                        request.request_id,
                        tensor_id,
                        tensor_key,
                        remote_address,
                        timeout_s,
                    )
                    continue
                self._scatter_lserve_pages(
                    raw_tensor,
                    page_size_bytes,
                    block_ids,
                    page_tensor,
                    request_id=request.request_id,
                    tensor_key=tensor_key,
                )
                self._debug_log_lserve_last_block_stats_after_scatter(
                    request=request,
                    tensor_key=tensor_key,
                    kv_cache_spec=kv_cache_spec,
                    block_ids=block_ids,
                    page_tensor=page_tensor,
                )
                if self._should_transfer_lserve_page_stats(
                    request,
                    group_idx,
                    kv_cache_spec,
                ):
                    stats_tensor_id = self._make_lserve_stats_tensor_id(
                        request.request_id,
                        layer_name,
                        group_idx,
                    )
                    stats_tensor = self.p2p_nccl_engine.recv_tensor(
                        stats_tensor_id,
                        remote_address,
                        timeout_s=timeout_s,
                    )
                    if stats_tensor is None:
                        logger.warning(
                            "P2P consumer missing LServe compact stats "
                            "request_id=%s tensor_id=%s layer=%s group=%d "
                            "remote=%s timeout_s=%s",
                            request.request_id,
                            stats_tensor_id,
                            layer_name,
                            group_idx,
                            remote_address,
                            timeout_s,
                        )
                        continue
                    self._lserve_decode_stats_sidecar[
                        (request.request_id, layer_name, group_idx)
                    ] = stats_tensor.contiguous()
                    self._debug_log(
                        "consumer registered LServe compact stats request_id=%s "
                        "layer=%s group=%d tensor_id=%s shape=%s dtype=%s",
                        request.request_id,
                        layer_name,
                        group_idx,
                        stats_tensor_id,
                        tuple(stats_tensor.shape),
                        stats_tensor.dtype,
                    )

        # Get the metadata
        metadata: KVConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, P2pNcclConnectorMetadata)

        if metadata is None:
            return

        # Load the KV for each request each layer
        for request in metadata.requests:
            request_id = request.request_id
            ip, port = self.parse_request_id(request_id, False)
            remote_address = ip + ":" + str(port + self._rank)
            self._debug_log(
                "consumer metadata request_id=%s num_tokens=%d groups=%d "
                "total_blocks=%d group_blocks=%s remote=%s",
                request_id,
                request.num_tokens,
                len(request.block_ids),
                request.total_num_blocks,
                [
                    _summarize_block_ids(group_block_ids)
                    for group_block_ids in request.block_ids
                ],
                remote_address,
            )
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]

                # Only process layers that have kv_cache
                # attribute (attention layers) Skip non-attention
                # layers like FusedMoE
                kv_cache = getattr(layer, "kv_cache", None)
                if kv_cache is None:
                    continue

                if layer_name in self._lserve_layer_info:
                    inject_lserve_kv(layer_name, request, remote_address)
                    continue

                layer = kv_cache

                tensor_id = request.request_id + "#" + layer_name
                timeout_s = _lserve_kv_recv_timeout_s()
                kv_cache = self.p2p_nccl_engine.recv_tensor(
                    tensor_id,
                    remote_address,
                    timeout_s=timeout_s,
                )

                if kv_cache is None:
                    logger.warning(
                        "🚧kv_cache is None, request_id=%s tensor_id=%s "
                        "remote=%s timeout_s=%s",
                        request.request_id,
                        tensor_id,
                        remote_address,
                        timeout_s,
                    )
                    continue

                inject_kv_into_layer(
                    layer,
                    kv_cache,
                    request.get_group_block_ids(0),
                    request.request_id,
                )

            # The first decode-side step for a P/D request consumes the
            # prefill worker's final prompt hidden row before computing logits.
            # Receive it alongside the request's KV payload so model execution
            # does not have to perform an out-of-band P2P wait in postprocess.
            if request.num_external_tokens and request.num_external_tokens > 0:
                self._prefetch_lserve_prefill_hidden_state(request_id, remote_address)

            # Receive IPC handles from prefill (one-time, first request only)
            if (
                not self._ipc_mapped_kv_ptrs
                and is_lserve_unified_kv_enabled()
                and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
                == "tma"
            ):
                self._try_receive_ipc_handles(request_id)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """Start saving the KV cache of the layer from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """

        # Only producer/prefill saves KV Cache
        if not self.is_producer:
            return

        assert self.p2p_nccl_engine is not None

        def extract_kv_from_layer(
            layer: torch.Tensor,
            block_ids: torch.Tensor,
        ) -> torch.Tensor:
            """
            Extract KV cache slices from a given attention layer tensor.

            This function handles multiple backend layouts:
              - MLA (Multi-Linear Attention) or FlashInfer: KV tensors are
                indexed along the first dimension.
              - FlashAttention: KV tensors are indexed along the second
                dimension.

            Args:
                layer (torch.Tensor): The KV cache from the attention layer.
                block_ids (torch.Tensor): Indices of blocks to extract.

            Returns:
                torch.Tensor: A tensor containing the extracted KV slices.
                Returns None if the layout is unsupported.
            """
            if (
                isinstance(attn_metadata, MLACommonMetadata) or layer.shape[1] == 2
            ):  # MLA or FlashInfer
                return layer[block_ids, ...]

            if layer.shape[0] == 2:  # FlashAttention
                return layer[:, block_ids, ...]

            return None

        connector_metadata = self._get_connector_metadata()
        assert isinstance(connector_metadata, P2pNcclConnectorMetadata)
        profile_enabled = _p2p_lserve_profile_enabled()
        profile_sync = profile_enabled and _p2p_lserve_profile_sync_enabled()
        for request in connector_metadata.requests:
            request_id = request.request_id
            ip, port = self.parse_request_id(request_id, True)
            remote_address = ip + ":" + str(port + self._rank)

            if layer_name in self._lserve_layer_info:
                transfer_tensors = self._get_lserve_transfer_tensors(
                    layer_name, kv_layer
                )
                if transfer_tensors is None:
                    continue
                for (
                    raw_tensor,
                    group_idx,
                    kv_cache_spec,
                    tensor_key,
                ) in transfer_tensors:
                    if raw_tensor is None:
                        logger.warning(
                            "P2P producer missing LServe raw tensor request_id=%s "
                            "layer=%s tensor_key=%s",
                            request_id,
                            layer_name,
                            tensor_key,
                        )
                        continue
                    if (
                        is_lserve_unified_kv_enabled()
                        and get_unified_kv_warm_policy() == "score_topk"
                        and kv_cache_spec.cache_mode == "retrieval"
                    ):
                        block_ids = self._get_lserve_score_topk_transfer_block_ids(
                            request,
                            layer_name,
                            group_idx,
                        )
                        logical_page_ids = None
                    else:
                        block_ids = request.get_lserve_transfer_block_ids(
                            group_idx,
                            kv_cache_spec,
                        )
                        logical_page_ids = (
                            request.get_lserve_retrieval_logical_page_ids(group_idx)
                        )
                    page_size_bytes = self._get_lserve_page_size_bytes(
                        raw_tensor, tensor_key, kv_cache_spec
                    )
                    self._debug_log(
                        "producer send request_id=%s remote=%s layer=%s "
                        "tensor_key=%s group=%d cache_mode=%s heads=%d "
                        "page_size=%d block_ids=%s logical_pages=%s "
                        "raw_shape=%s raw_dtype=%s",
                        request_id,
                        remote_address,
                        layer_name,
                        tensor_key,
                        group_idx,
                        kv_cache_spec.cache_mode,
                        kv_cache_spec.num_kv_heads,
                        page_size_bytes,
                        _summarize_block_ids(block_ids),
                        None
                        if logical_page_ids is None
                        else _summarize_block_ids(logical_page_ids),
                        tuple(raw_tensor.shape),
                        raw_tensor.dtype,
                    )
                    if len(block_ids) == 0 or page_size_bytes == 0:
                        if self._should_transfer_lserve_page_stats(
                            request,
                            group_idx,
                            kv_cache_spec,
                        ):
                            stats_block_ids = request.get_group_block_ids(group_idx)
                            stats_tensor = self._gather_lserve_page_slices(
                                raw_tensor,
                                page_size_bytes,
                                stats_block_ids,
                                slice_start=kv_cache_spec.kv_tensor_block_bytes,
                                slice_bytes=kv_cache_spec.minmax_stats_bytes,
                            )
                            if stats_tensor is None:
                                logger.warning(
                                    "P2P producer failed to gather LServe compact "
                                    "stats request_id=%s layer=%s group=%d "
                                    "stats_pages=%d page_size=%d stats_bytes=%d",
                                    request_id,
                                    layer_name,
                                    group_idx,
                                    len(stats_block_ids),
                                    page_size_bytes,
                                    kv_cache_spec.minmax_stats_bytes,
                                )
                                continue
                            self.p2p_nccl_engine.send_tensor(
                                self._make_lserve_stats_tensor_id(
                                    request_id,
                                    layer_name,
                                    group_idx,
                                ),
                                stats_tensor,
                                remote_address,
                            )
                        continue
                    if profile_enabled:
                        _p2p_profile_sync_cuda(profile_sync)
                        gather_start = time.perf_counter()
                    page_tensor = self._gather_lserve_pages(
                        raw_tensor,
                        page_size_bytes,
                        block_ids,
                    )
                    if profile_enabled:
                        _p2p_profile_sync_cuda(profile_sync)
                        gather_end = time.perf_counter()
                    if page_tensor is None:
                        continue
                    if profile_enabled:
                        send_start = time.perf_counter()
                    self.p2p_nccl_engine.send_tensor(
                        request_id + "#" + tensor_key, page_tensor, remote_address
                    )
                    if profile_enabled:
                        logger.warning(
                            "[LSERVE_PD_PROFILE] producer_save_layer "
                            "request_id=%s layer=%s tensor_key=%s group=%d "
                            "cache_mode=%s pages=%d bytes=%d gather=%.6fs "
                            "send_enqueue=%.6fs sync=%s",
                            request_id,
                            layer_name,
                            tensor_key,
                            group_idx,
                            kv_cache_spec.cache_mode,
                            len(block_ids),
                            page_tensor.numel() * page_tensor.element_size(),
                            gather_end - gather_start,
                            time.perf_counter() - send_start,
                            profile_sync,
                        )
                    if self._should_transfer_lserve_page_stats(
                        request,
                        group_idx,
                        kv_cache_spec,
                    ):
                        stats_block_ids = request.get_group_block_ids(group_idx)
                        stats_tensor = self._gather_lserve_page_slices(
                            raw_tensor,
                            page_size_bytes,
                            stats_block_ids,
                            slice_start=kv_cache_spec.kv_tensor_block_bytes,
                            slice_bytes=kv_cache_spec.minmax_stats_bytes,
                        )
                        if stats_tensor is None:
                            logger.warning(
                                "P2P producer failed to gather LServe compact "
                                "stats request_id=%s layer=%s group=%d "
                                "stats_pages=%d page_size=%d stats_bytes=%d",
                                request_id,
                                layer_name,
                                group_idx,
                                len(stats_block_ids),
                                page_size_bytes,
                                kv_cache_spec.minmax_stats_bytes,
                            )
                            continue
                        stats_tensor_id = self._make_lserve_stats_tensor_id(
                            request_id,
                            layer_name,
                            group_idx,
                        )
                        self._debug_log(
                            "producer send LServe compact stats request_id=%s "
                            "remote=%s layer=%s group=%d tensor_id=%s "
                            "logical_pages=%d shape=%s dtype=%s",
                            request_id,
                            remote_address,
                            layer_name,
                            group_idx,
                            stats_tensor_id,
                            len(stats_block_ids),
                            tuple(stats_tensor.shape),
                            stats_tensor.dtype,
                        )
                        self.p2p_nccl_engine.send_tensor(
                            stats_tensor_id,
                            stats_tensor,
                            remote_address,
                        )
                continue

            if profile_enabled:
                _p2p_profile_sync_cuda(profile_sync)
                gather_start = time.perf_counter()
            kv_cache = extract_kv_from_layer(kv_layer, request.get_group_block_ids(0))
            if profile_enabled:
                _p2p_profile_sync_cuda(profile_sync)
                gather_end = time.perf_counter()
            if kv_cache is None:
                logger.warning(
                    "P2P producer extracted empty kv_cache request_id=%s "
                    "layer=%s remote_address=%s block_count=%d",
                    request_id,
                    layer_name,
                    remote_address,
                    len(request.get_group_block_ids(0)),
                )
                continue
            if profile_enabled:
                send_start = time.perf_counter()
            self.p2p_nccl_engine.send_tensor(
                request_id + "#" + layer_name, kv_cache, remote_address
            )
            if profile_enabled:
                logger.warning(
                    "[LSERVE_PD_PROFILE] producer_save_layer request_id=%s "
                    "layer=%s pages=%d bytes=%d gather=%.6fs "
                    "send_enqueue=%.6fs sync=%s",
                    request_id,
                    layer_name,
                    len(request.get_group_block_ids(0)),
                    kv_cache.numel() * kv_cache.element_size(),
                    gather_end - gather_start,
                    time.perf_counter() - send_start,
                    profile_sync,
                )

    def _get_lserve_score_topk_target_block_ids(
        self,
        request: ReqMeta,
        layer_name: str,
        group_idx: int,
    ) -> torch.Tensor:
        """Return decode target block ids for layer score-topk pages."""
        group_block_ids = request.get_group_block_ids(group_idx)
        selected_pages = read_lserve_layer_score_topk_warm_pages(
            request.request_id,
            layer_name,
            group_idx,
            len(group_block_ids),
        )
        if selected_pages is None:
            selected_pages = read_lserve_score_topk_warm_pages(
                request.request_id,
                group_idx,
                len(group_block_ids),
            )
        if selected_pages is None:
            logical_page_ids = request.get_lserve_retrieval_logical_page_ids(group_idx)
            selected_count = len(logical_page_ids) if logical_page_ids is not None else 0
        else:
            selected_count = len(selected_pages)
        if selected_count <= 0:
            return torch.empty(0, dtype=torch.long)
        local_block_ids = [
            int(block_id)
            for block_id in group_block_ids.tolist()
            if int(block_id) != LSERVE_REMOTE_BLOCK_ID
        ]
        return torch.tensor(local_block_ids[:selected_count], dtype=torch.long)

    def _get_lserve_score_topk_transfer_block_ids(
        self,
        request: ReqMeta,
        layer_name: str,
        group_idx: int,
    ) -> torch.Tensor:
        """Return producer physical block ids for layer score-topk pages."""
        source_block_ids = request.get_group_block_ids(group_idx)
        selected_pages = read_lserve_layer_score_topk_warm_pages(
            request.request_id,
            layer_name,
            group_idx,
            len(source_block_ids),
        )
        if selected_pages is None:
            selected_pages = read_lserve_score_topk_warm_pages(
                request.request_id,
                group_idx,
                len(source_block_ids),
            )
        if selected_pages is None:
            logical_page_ids = request.get_lserve_retrieval_logical_page_ids(group_idx)
            if logical_page_ids is not None:
                selected_pages = [int(page_id) for page_id in logical_page_ids.tolist()]
            else:
                selected_pages = select_lserve_unified_kv_warm_pages(
                    len(source_block_ids)
                )
        valid_pages = [
            page_id for page_id in selected_pages
            if 0 <= page_id < len(source_block_ids)
        ]
        if not valid_pages:
            return torch.empty(0, dtype=torch.long)
        index = torch.tensor(valid_pages, dtype=torch.long)
        return source_block_ids.index_select(0, index)

    def _send_deferred_lserve_score_topk_pages(self) -> None:
        """Send retrieval pages after score-topk has produced group unions."""
        if (
            not self.is_producer
            or not is_lserve_unified_kv_enabled()
            or get_unified_kv_warm_policy() != "score_topk"
            or not self._lserve_layer_info
        ):
            return
        connector_metadata = self._get_connector_metadata()
        if not isinstance(connector_metadata, P2pNcclConnectorMetadata):
            return
        no_compile_layers = self._vllm_config.compilation_config.static_forward_context
        for request in connector_metadata.requests:
            try:
                ip, port = self.parse_request_id(request.request_id, True)
            except ValueError:
                continue
            remote_address = ip + ":" + str(port + self._rank)
            for layer_name in self._lserve_fetch_layer_names:
                sent_key = (request.request_id, layer_name, "retrieval")
                if sent_key in self._lserve_score_topk_deferred_sent:
                    continue
                layer_module = no_compile_layers.get(layer_name)
                if layer_module is None:
                    continue
                kv_cache = getattr(layer_module, "kv_cache", None)
                transfer_tensors = self._get_lserve_transfer_tensors(layer_name, kv_cache)
                if transfer_tensors is None:
                    continue
                for raw_tensor, group_idx, kv_cache_spec, tensor_key in transfer_tensors:
                    if kv_cache_spec.cache_mode != "retrieval" or raw_tensor is None:
                        continue
                    page_size_bytes = self._get_lserve_page_size_bytes(
                        raw_tensor,
                        tensor_key,
                        kv_cache_spec,
                    )
                    block_ids = self._get_lserve_score_topk_transfer_block_ids(
                        request,
                        layer_name,
                        group_idx,
                    )
                    self._debug_log(
                        "producer deferred score_topk send request_id=%s remote=%s "
                        "layer=%s tensor_key=%s group=%d pages=%d block_ids=%s",
                        request.request_id,
                        remote_address,
                        layer_name,
                        tensor_key,
                        group_idx,
                        len(block_ids),
                        _summarize_block_ids(block_ids),
                    )
                    if len(block_ids) > 0 and page_size_bytes > 0:
                        page_tensor = self._gather_lserve_pages(
                            raw_tensor,
                            page_size_bytes,
                            block_ids,
                        )
                        if page_tensor is not None:
                            self.p2p_nccl_engine.send_tensor(
                                request.request_id + "#" + tensor_key,
                                page_tensor,
                                remote_address,
                            )
                    if self._should_transfer_lserve_page_stats(
                        request,
                        group_idx,
                        kv_cache_spec,
                    ):
                        stats_block_ids = request.get_group_block_ids(group_idx)
                        stats_tensor = self._gather_lserve_page_slices(
                            raw_tensor,
                            page_size_bytes,
                            stats_block_ids,
                            slice_start=kv_cache_spec.kv_tensor_block_bytes,
                            slice_bytes=kv_cache_spec.minmax_stats_bytes,
                        )
                        if stats_tensor is not None:
                            self.p2p_nccl_engine.send_tensor(
                                self._make_lserve_stats_tensor_id(
                                    request.request_id,
                                    layer_name,
                                    group_idx,
                                ),
                                stats_tensor,
                                remote_address,
                            )
                    self._lserve_score_topk_deferred_sent.add(sent_key)

    def wait_for_save(self):
        if self.is_producer:
            assert self.p2p_nccl_engine is not None
            profile_enabled = _p2p_lserve_profile_enabled()
            if profile_enabled:
                start = time.perf_counter()
            self.p2p_nccl_engine.wait_for_sent()
            if profile_enabled:
                logger.warning(
                    "[LSERVE_PD_PROFILE] producer_wait_for_save elapsed=%.6fs",
                    time.perf_counter() - start,
                )

    def get_finished(
        self, finished_req_ids: set[str], **kwargs: Any
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer,
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """

        assert self.p2p_nccl_engine is not None

        producer_unified_kv = (
            self.is_producer and _lserve_unified_kv_host_fetch_enabled()
        )

        # Decode side (Part A0 / D7): for each request that finished generating
        # on this worker, notify the producer it is safe to release the pinned
        # KV blocks. Each decode worker sends its own notification so the
        # default per-world_size aggregation on the producer releases only after
        # all decode workers are done.
        if not self.is_producer and _lserve_unified_kv_host_fetch_enabled():
            for request_id in finished_req_ids:
                self._send_lserve_decode_done(request_id)

        no_compile_layers = self._vllm_config.compilation_config.static_forward_context
        for request_id in finished_req_ids:
            if not producer_unified_kv:
                self._drop_lserve_request_state(request_id)
            self._lserve_score_topk_pages_by_request.pop(request_id, None)
            self._lserve_layer_score_topk_pages_by_request.pop(request_id, None)
            self._lserve_layer_score_topk_head_pages_by_request.pop(
                request_id,
                None,
            )
            self._lserve_score_topk_deferred_sent = {
                sent_key for sent_key in self._lserve_score_topk_deferred_sent
                if sent_key[0] != request_id
            }
            for stats_key in list(self._lserve_decode_stats_sidecar):
                if stats_key[0] == request_id:
                    self._lserve_decode_stats_sidecar.pop(stats_key, None)

        finished_sending, finished_recving = self.p2p_nccl_engine.get_finished(
            finished_req_ids, no_compile_layers
        )

        # Producer side (Part A0 / D7): release KV blocks for pinned Unified-KV
        # requests once decode signals completion (or the timeout backstop
        # fires). Surface released ids in finished_sending so the scheduler
        # frees the producer blocks; drop the per-request snapshot now.
        if producer_unified_kv:
            released = self._release_lserve_pending_send()
            if released:
                for request_id in released:
                    self._drop_lserve_request_state(request_id)
                finished_sending = (finished_sending or set()) | released

        return finished_sending or None, finished_recving or None

    # ==============================
    # Scheduler-side methods
    # ==============================

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        if self.is_producer:
            return 0, False

        prompt_token_ids = request.prompt_token_ids or []
        num_external_tokens = len(prompt_token_ids) - 1 - num_computed_tokens

        if num_external_tokens < 0:
            num_external_tokens = 0

        self._debug_log(
            "matched tokens request_id=%s prompt_tokens=%d "
            "num_computed_tokens=%d num_external_tokens=%d",
            request.request_id,
            len(prompt_token_ids),
            num_computed_tokens,
            num_external_tokens,
        )
        return num_external_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.
        """
        if not self.is_producer and num_external_tokens > 0:
            block_ids = blocks.get_block_ids()
            self._debug_log(
                "consumer alloc request_id=%s num_external_tokens=%d "
                "groups=%d group_blocks=%s",
                request.request_id,
                num_external_tokens,
                len(block_ids),
                [
                    f"len={len(group)} values={list(group)[:8]}"
                    for group in block_ids
                ],
            )
            self._requests_need_load[request.request_id] = (
                request,
                block_ids,
                num_external_tokens,
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify any fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """

        meta = P2pNcclConnectorMetadata()

        for new_req in scheduler_output.scheduled_new_reqs:
            if self.is_producer:
                num_scheduled_tokens = (scheduler_output.num_scheduled_tokens)[
                    new_req.req_id
                ]
                num_tokens = num_scheduled_tokens + new_req.num_computed_tokens
                # the request's prompt is chunked prefill
                if num_tokens < len(new_req.prompt_token_ids or []):
                    # 'CachedRequestData' has no attribute 'prompt_token_ids'
                    self._debug_log(
                        "producer chunked prefill continue request_id=%s "
                        "num_tokens=%d prompt_tokens=%d groups=%d block_ids=%s",
                        new_req.req_id,
                        num_tokens,
                        len(new_req.prompt_token_ids or []),
                        len(new_req.block_ids),
                        _summarize_group_block_ids(new_req.block_ids),
                    )
                    self.chunked_prefill[new_req.req_id] = (
                        new_req.block_ids,
                        new_req.prompt_token_ids,
                    )
                    continue
                # the request's prompt is not chunked prefill
                self._debug_log(
                    "producer meta add new request_id=%s num_tokens=%d "
                    "prompt_tokens=%d groups=%d block_ids=%s",
                    new_req.req_id,
                    num_tokens,
                    len(new_req.prompt_token_ids or []),
                    len(new_req.block_ids),
                    _summarize_group_block_ids(new_req.block_ids),
                )
                lserve_pk_slot, lserve_pk_slot_epoch = (
                    self._allocate_lserve_pk_slot(new_req.req_id)
                    if _lserve_unified_kv_tma_fetch_enabled()
                    else (None, None)
                )
                meta.add_request(
                    request_id=new_req.req_id,
                    token_ids=new_req.prompt_token_ids or [],
                    block_ids=new_req.block_ids,
                    block_size=self._block_size,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(
                            new_req.block_ids,
                            request_id=new_req.req_id,
                        )
                    ),
                    lserve_pk_slot=lserve_pk_slot,
                    lserve_pk_slot_epoch=lserve_pk_slot_epoch,
                )
                if _lserve_unified_kv_host_fetch_enabled():
                    self._lserve_fetch_requests[new_req.req_id] = meta.requests[-1]
                    self._lserve_fetch_next_recv_seq.setdefault(new_req.req_id, 0)
                continue
            if new_req.req_id in self._requests_need_load:
                request, _, num_external_tokens = self._requests_need_load.pop(
                    new_req.req_id
                )
                lserve_pk_slot, lserve_pk_slot_epoch = (
                    self._get_lserve_pk_slot_params(request)
                )
                self._debug_log(
                    "consumer meta add new request_id=%s prompt_tokens=%d "
                    "num_external_tokens=%d groups=%d block_ids=%s",
                    new_req.req_id,
                    len(new_req.prompt_token_ids or []),
                    num_external_tokens,
                    len(new_req.block_ids),
                    _summarize_group_block_ids(new_req.block_ids),
                )
                meta.add_request(
                    request_id=new_req.req_id,
                    token_ids=new_req.prompt_token_ids or [],
                    block_ids=new_req.block_ids,
                    block_size=self._block_size,
                    num_external_tokens=num_external_tokens,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(
                            new_req.block_ids,
                            request_id=new_req.req_id,
                        )
                    ),
                    lserve_pk_slot=lserve_pk_slot,
                    lserve_pk_slot_epoch=lserve_pk_slot_epoch,
                )

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            new_block_ids = cached_reqs.new_block_ids[i]
            resumed_from_preemption = req_id in cached_reqs.resumed_req_ids

            if self.is_producer:
                num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
                num_tokens = num_scheduled_tokens + num_computed_tokens
                assert req_id in self.chunked_prefill
                assert new_block_ids is not None
                block_ids = new_block_ids
                if not resumed_from_preemption:
                    prev_block_ids = self.chunked_prefill[req_id][0]
                    block_ids = tuple(
                        prev_group + new_group
                        for prev_group, new_group in zip(
                            prev_block_ids, block_ids, strict=True
                        )
                    )
                prompt_token_ids = self.chunked_prefill[req_id][1]
                assert prompt_token_ids is not None
                # the request's prompt is chunked prefill again
                if num_tokens < len(prompt_token_ids):
                    self._debug_log(
                        "producer chunked prefill cached continue request_id=%s "
                        "num_tokens=%d prompt_tokens=%d groups=%d block_ids=%s",
                        req_id,
                        num_tokens,
                        len(prompt_token_ids),
                        len(block_ids),
                        _summarize_group_block_ids(block_ids),
                    )
                    self.chunked_prefill[req_id] = (block_ids, prompt_token_ids)
                    continue
                # the request's prompt is all prefilled finally
                self._debug_log(
                    "producer meta add cached request_id=%s num_tokens=%d "
                    "prompt_tokens=%d groups=%d block_ids=%s",
                    req_id,
                    num_tokens,
                    len(prompt_token_ids),
                    len(block_ids),
                    _summarize_group_block_ids(block_ids),
                )
                lserve_pk_slot, lserve_pk_slot_epoch = (
                    self._allocate_lserve_pk_slot(req_id)
                    if _lserve_unified_kv_tma_fetch_enabled()
                    else (None, None)
                )
                meta.add_request(
                    request_id=req_id,
                    token_ids=prompt_token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(
                            block_ids,
                            request_id=req_id,
                        )
                    ),
                    lserve_pk_slot=lserve_pk_slot,
                    lserve_pk_slot_epoch=lserve_pk_slot_epoch,
                )
                if _lserve_unified_kv_host_fetch_enabled():
                    self._lserve_fetch_requests[req_id] = meta.requests[-1]
                    self._lserve_fetch_next_recv_seq.setdefault(req_id, 0)
                self.chunked_prefill.pop(req_id, None)
                continue

            # NOTE(rob): here we rely on the resumed requests being
            # the first N requests in the list scheduled_cache_reqs.
            if not resumed_from_preemption:
                break
            if req_id in self._requests_need_load:
                request, _, num_external_tokens = self._requests_need_load.pop(req_id)
                total_tokens = num_computed_tokens + 1
                token_ids = request.all_token_ids[:total_tokens]

                # NOTE(rob): For resumed req, new_block_ids is all
                # of the block_ids for the request.
                assert new_block_ids is not None
                block_ids = new_block_ids

                self._debug_log(
                    "consumer meta add resumed request_id=%s total_tokens=%d "
                    "num_computed_tokens=%d num_external_tokens=%d "
                    "groups=%d block_ids=%s",
                    req_id,
                    total_tokens,
                    num_computed_tokens,
                    num_external_tokens,
                    len(block_ids),
                    _summarize_group_block_ids(block_ids),
                )
                lserve_pk_slot, lserve_pk_slot_epoch = (
                    self._get_lserve_pk_slot_params(request)
                )
                meta.add_request(
                    request_id=req_id,
                    token_ids=token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                    num_external_tokens=num_external_tokens,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(
                            block_ids,
                            request_id=req_id,
                        )
                    ),
                    lserve_pk_slot=lserve_pk_slot,
                    lserve_pk_slot_epoch=lserve_pk_slot_epoch,
                )

        self._requests_need_load.clear()
        self._log_lserve_phase0_metadata(meta)
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """

        self.chunked_prefill.pop(request.request_id, None)

        # Part A0 / D7: on the producer, a Unified-KV request's physical KV
        # blocks must stay pinned for the whole decode lifetime, because decode
        # fetches missing retrieval pages from them on demand. Defer the free
        # (return delay_free_blocks=True) and keep the ReqMeta snapshot alive;
        # the blocks (and any PK slot) are released only from get_finished once
        # decode notifies completion or the send timeout fires.
        producer_unified_kv = (
            self.is_producer and _lserve_unified_kv_host_fetch_enabled()
        )
        delay_free_blocks = False
        if producer_unified_kv and request.request_id in self._lserve_fetch_requests:
            delay_free_blocks = True
            self._lserve_pending_send[request.request_id] = (
                time.monotonic() + _lserve_unified_kv_send_timeout_s()
            )
            self._unified_kv_debug_log(
                "A0 producer pin request_id=%s timeout_s=%.1f",
                request.request_id,
                _lserve_unified_kv_send_timeout_s(),
            )

        kv_transfer_params = (
            self._make_lserve_pk_slot_params(request.request_id)
            if (
                delay_free_blocks
                and producer_unified_kv
                and _lserve_unified_kv_tma_fetch_enabled()
            )
            else None
        )

        if not delay_free_blocks:
            self._drop_lserve_request_state(request.request_id)
        self._lserve_score_topk_pages_by_request.pop(request.request_id, None)
        self._lserve_layer_score_topk_pages_by_request.pop(request.request_id, None)
        self._lserve_layer_score_topk_head_pages_by_request.pop(
            request.request_id,
            None,
        )
        self._lserve_score_topk_deferred_sent = {
            sent_key for sent_key in self._lserve_score_topk_deferred_sent
            if sent_key[0] != request.request_id
        }
        for stats_key in list(self._lserve_decode_stats_sidecar):
            if stats_key[0] == request.request_id:
                self._lserve_decode_stats_sidecar.pop(stats_key, None)

        return delay_free_blocks, kv_transfer_params

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Handle request completion for multi-group KV layouts such as LServe."""
        first_group_block_ids = block_ids[0] if block_ids else []
        return self.request_finished(request, first_group_block_ids)

    def update_connector_output(self, connector_output: "KVConnectorOutput"):
        """Drop scheduler-side LServe state once workers report send completion."""
        for request_id in connector_output.finished_sending or ():
            self._drop_lserve_request_state(request_id)

    # ==============================
    # Static methods
    # ==============================

    @staticmethod
    def parse_request_id(request_id: str, is_prefill=True) -> tuple[str, int]:
        # Regular expression to match the string hostname and integer port
        if is_prefill:
            pattern = r"___decode_addr_(.*?):(\d+)(?:_|$)"
        else:
            pattern = r"___prefill_addr_(.*?):(\d+)___decode_addr_"

        # Use re.search to find the pattern in the request_id
        match = re.search(pattern, request_id)
        if match:
            # Extract the ranks
            ip = match.group(1)
            port = int(match.group(2))

            return ip, port
        raise ValueError(f"Request id {request_id} does not contain hostname and port")

    @staticmethod
    def check_tensors_except_dim(tensor1, tensor2, dim):
        shape1 = tensor1.size()
        shape2 = tensor2.size()

        if len(shape1) != len(shape2) or not all(
            s1 == s2 for i, (s1, s2) in enumerate(zip(shape1, shape2)) if i != dim
        ):
            raise NotImplementedError(
                "Currently, only symmetric TP is supported. Asymmetric TP, PP,"
                "and others will be supported in future PRs."
            )
