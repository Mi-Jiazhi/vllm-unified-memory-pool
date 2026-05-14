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
    is_lserve_unified_kv_enabled,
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
    """Return whether Phase 3 host-orchestrated remote fetch is enabled."""
    return (
        is_lserve_unified_kv_enabled()
        and os.environ.get("LSERVE_UNIFIED_KV_FETCH_MODE", "host").lower()
        == "host"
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
            )
        )


class P2pNcclConnector(KVConnectorBase_V1, SupportsHMA):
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
        self._lserve_fetch_service_thread: threading.Thread | None = None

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
            for request in connector_metadata.requests:
                self._lserve_fetch_requests[request.request_id] = request
                self._lserve_fetch_next_recv_seq.setdefault(request.request_id, 0)

        for request in connector_metadata.requests:
            try:
                ip, port = self.parse_request_id(request.request_id, self.is_producer)
            except ValueError:
                continue
            self._request_remote_addresses[request.request_id] = (
                ip + ":" + str(port + self._rank)
            )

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

    def _build_lserve_retrieval_logical_page_ids(
        self,
        block_ids: tuple[list[int], ...],
    ) -> dict[int, list[int]] | None:
        """Build selected retrieval logical pages for Unified KV transfer."""
        if not is_lserve_unified_kv_enabled() or not self._lserve_layer_info:
            return None

        selections: dict[int, list[int]] = {}
        for group_idx in self._get_lserve_retrieval_group_ids():
            if group_idx >= len(block_ids):
                continue
            num_logical_pages = len(block_ids[group_idx])
            selections[group_idx] = select_lserve_unified_kv_warm_pages(
                num_logical_pages
            )
        return selections or None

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
        """Return whether initial transfer should include compact stats."""
        return (
            _lserve_unified_kv_host_fetch_enabled()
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

        no_compile_layers = self._vllm_config.compilation_config.static_forward_context
        for request_id in finished_req_ids:
            if not (self.is_producer and _lserve_unified_kv_host_fetch_enabled()):
                self._request_remote_addresses.pop(request_id, None)
                self._lserve_fetch_requests.pop(request_id, None)
                self._lserve_fetch_next_recv_seq.pop(request_id, None)
                self._lserve_fetch_next_send_seq.pop(request_id, None)
            for stats_key in list(self._lserve_decode_stats_sidecar):
                if stats_key[0] == request_id:
                    self._lserve_decode_stats_sidecar.pop(stats_key, None)
        return self.p2p_nccl_engine.get_finished(finished_req_ids, no_compile_layers)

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
                meta.add_request(
                    request_id=new_req.req_id,
                    token_ids=new_req.prompt_token_ids or [],
                    block_ids=new_req.block_ids,
                    block_size=self._block_size,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(
                            new_req.block_ids
                        )
                    ),
                )
                continue
            if new_req.req_id in self._requests_need_load:
                _, _, num_external_tokens = self._requests_need_load.pop(
                    new_req.req_id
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
                            new_req.block_ids
                        )
                    ),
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
                meta.add_request(
                    request_id=req_id,
                    token_ids=prompt_token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(block_ids)
                    ),
                )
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
                meta.add_request(
                    request_id=req_id,
                    token_ids=token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                    num_external_tokens=num_external_tokens,
                    lserve_retrieval_logical_page_ids=(
                        self._build_lserve_retrieval_logical_page_ids(block_ids)
                    ),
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
        if not (self.is_producer and _lserve_unified_kv_host_fetch_enabled()):
            self._request_remote_addresses.pop(request.request_id, None)
            self._lserve_fetch_requests.pop(request.request_id, None)
            self._lserve_fetch_next_recv_seq.pop(request.request_id, None)
            self._lserve_fetch_next_send_seq.pop(request.request_id, None)
        for stats_key in list(self._lserve_decode_stats_sidecar):
            if stats_key[0] == request.request_id:
                self._lserve_decode_stats_sidecar.pop(stats_key, None)

        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Handle request completion for multi-group KV layouts such as LServe."""
        first_group_block_ids = block_ids[0] if block_ids else []
        return self.request_finished(request, first_group_block_ids)

    # ==============================
    # Static methods
    # ==============================

    @staticmethod
    def parse_request_id(request_id: str, is_prefill=True) -> tuple[str, int]:
        # Regular expression to match the string hostname and integer port
        if is_prefill:
            pattern = r"___decode_addr_(.*):(\d+)"
        else:
            pattern = r"___prefill_addr_(.*):(\d+)___"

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
