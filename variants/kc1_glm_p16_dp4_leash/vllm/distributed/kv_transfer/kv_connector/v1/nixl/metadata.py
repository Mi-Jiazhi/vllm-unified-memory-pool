# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata dataclasses and helpers for the NIXL connector."""

from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import init_logger
from vllm.v1.unified_kv.admission import UnifiedKVAdmissionCommandMetadata
from vllm.v1.unified_kv.c4a_permutation import C4APermuteSpec
from vllm.v1.unified_kv.static_transfer import StaticWarmTransferSpec

logger = init_logger(__name__)

TransferHandle = int
ReqId = str

GET_META_MSG = b"get_meta_msg"

# Push-mode (WRITE-based) registration notification.
# Sent worker-to-worker over NIXL: D worker -> P worker, encoded as
# PUSH_REG_NOTIF_PREFIX + msgpack(registration_data).
PUSH_REG_NOTIF_PREFIX = b"PUSH_REG:"
#
# NIXL Connector Version
#
# Increment this version whenever there is an incompatible change to:
#   - NixlAgentMetadata schema
#   - kv_transfer_params schema or semantics
#   - NIXL transfer protocol or wire format
#   - KV cache memory layout or block organization
#   - Any other change that breaks P/D interoperability
#
# Version History:
#   1: Initial version with compatibility checking
#   2: Add remote_request_id to kv_transfer_params
#   3: Add physical_blocks_per_logical_kv_block to NixlAgentMetadata
#   4: Add KV block lease renewal through heartbeats
#   5: Add packed per-layer page regions for Unified KV demand fetch
#   6: Add prefill_request_id for compact miss-page peer fetch
#
NIXL_CONNECTOR_VERSION: int = 6


@dataclass(frozen=True)
class NixlPackedLayerRegion:
    """One layer slot repeated in every block of a packed KV allocation."""

    layer_name: str
    namespace_id: int
    region_ordinal: int
    payload_bytes: int
    slot_bytes: int
    frame_stride_bytes: int
    layer_offset_bytes: int
    num_blocks: int


@dataclass(frozen=True)
class NixlPackedBundleRegion:
    """Contiguous multi-layer span repeated in every Universal Block."""

    bundle_key: str
    layer_names: tuple[str, ...]
    bundle_ordinal: int
    payload_bytes: int
    frame_stride_bytes: int
    offset_bytes: int
    num_blocks: int


@dataclass
class NixlAgentMetadata:
    engine_id: str
    agent_metadata: bytes
    kv_caches_base_addr: list[int]
    device_id: int
    num_blocks: int
    block_lens: list[int]
    kv_cache_layout: str
    block_size: int
    ssm_sizes: tuple[int, int]
    attn_backend_name: str
    physical_blocks_per_logical_kv_block: int
    packed_layer_regions: tuple[NixlPackedLayerRegion, ...] = ()
    packed_bundle_regions: tuple[NixlPackedBundleRegion, ...] = ()
    archive_protocol_version: int = 0
    # The producer re-homes displaced prompt pages when a consumer finishes.
    apc_restore: bool = False
    # Pipeline stage of this agent and how the model's layers split across
    # stages (KVCacheConfig.pp_layer_split); P and D pair stage by stage.
    pp_rank: int = 0
    pp_size: int = 1
    pp_layer_split: str = ""


@dataclass
class NixlHandshakePayload(KVConnectorHandshakeMetadata):
    """
    Wrapper for NIXL handshake sent over the wire.

    Enables two-phase decoding for graceful compatibility checking:
    1. Decode NixlHandshakePayload to get compatibility_hash
    2. Compute local hash and compare
    3. Only if hashes match, decode agent_metadata_bytes

    This prevents decoder errors when NixlAgentMetadata schema is
    incompatible, allowing graceful failure with clear error message.
    """

    compatibility_hash: str
    agent_metadata_bytes: bytes  # NixlAgentMetadata encoded


def compute_nixl_compatibility_hash(
    vllm_config: VllmConfig, attn_backend_name: str, cross_layers_blocks: bool
) -> str:
    """
    Compute compatibility hash for NIXL KV transfer.

    Hash only the factors that affect whether two NIXL instances can
    successfully transfer KV cache data.

    Factors included:
    - vLLM version and NIXL connector version
    - Model architecture (name, dtype, KV heads, layers)
    - KV cache format (dtype, sliding window)
    - Attention backend

    Note: Factors like tensor_parallel_size, block_size, and kv_cache_layout
    are validated at runtime in _validate_remote_agent_handshake and are not
    included in this hash to support heterogeneous deployments.

    Note - the set of factors are likely to evolve significantly over
    time to be more or less permissive.

    Returns:
        SHA-256 hex digest
    """
    from vllm import __version__ as vllm_version
    from vllm.config.utils import hash_factors

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    is_hma_enabled = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    factors = {
        # Version compatibility
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        # Model architecture - affects KV cache shape
        "model": model_config.model,
        "dtype": str(model_config.dtype),
        "num_kv_heads": model_config.get_total_num_kv_heads(),
        "head_size": model_config.get_head_size(),
        "num_hidden_layers": model_config.get_total_num_hidden_layers(),
        # Attention backend and KV cache dtype affect memory layout
        "attn_backend_name": attn_backend_name,
        "cache_dtype": str(cache_config.cache_dtype),
        "cross_layers_blocks": cross_layers_blocks,
        "is_hma_enabled": is_hma_enabled,
    }

    compat_hash = hash_factors(factors)
    logger.debug(
        "NIXL compatibility hash: %s (model=%s, dtype=%s, num_kv_heads=%d, "
        "cache_dtype=%s, attn_backend=%s)",
        compat_hash,
        factors["model"],
        factors["dtype"],
        factors["num_kv_heads"],
        factors["cache_dtype"],
        attn_backend_name,
    )
    return compat_hash


@dataclass
class HeartbeatInfo:
    """Heartbeat data for a single remote engine, sent from D worker to P."""

    req_ids: set[ReqId]
    host: str
    port: int
    tp_size: int


@dataclass
class RemoteMeta:
    block_ids: tuple[tuple[int, ...], ...]
    host: str
    port: int
    engine_id: str
    request_id: str
    # Producer-assigned 64-bit id, unique for the producer process lifetime and
    # never reused. The consumer only stores it and hands it back, so it does
    # not need to know which physical blocks it stands for.
    prefill_request_id: int = 0
    request_generation: int = 0


@dataclass
class ReqMeta:
    local_block_ids: BlockIds
    # To be used when logical block size does not match the kernel block size
    local_physical_block_ids: BlockIds
    tp_size: int
    remote: RemoteMeta | None = None
    # Remote block size, discovered during NIXL handshake (push mode).
    remote_block_size: int | None = None
    static_warm_transfers: tuple[StaticWarmTransferSpec, ...] = ()
    # Initial static residency is only a filtered view. ``remote.block_ids``
    # remains the complete producer directory for later demand fetches.
    initial_remote_block_ids: tuple[tuple[int, ...], ...] | None = None
    request_generation: int = 0
    handoff_epoch: int = 0
    local_request_generation: int = 0
    is_import: bool = False
    # The producer's pipeline layout (kv_transfer_params); must equal ours.
    pp_size: int = 1
    pp_layer_split: str = ""


class NixlConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.reqs_to_recv: dict[ReqId, ReqMeta] = {}
        self.unified_kv_archive_commands: tuple[dict[str, Any], ...] = ()
        self.reqs_to_save: dict[ReqId, ReqMeta] = {}
        self.reqs_to_send: dict[ReqId, float] = {}
        self.reqs_in_batch: set[ReqId] = set()
        self.reqs_not_processed: set[ReqId] = set()
        # Heartbeat data grouped by remote engine, sent by D worker to P.
        self.heartbeat_by_engine: dict[EngineId, HeartbeatInfo] = {}
        # Push mode (D side): registration data the D worker should send to
        # P workers via NIXL notification on this step.
        self.push_registrations: dict[ReqId, dict[str, Any]] = {}
        # Push mode (P side): newly finished request blocks to be matched
        # against pending D registrations on the P worker.
        self.push_finished_blocks: dict[ReqId, BlockIds] = {}
        self.unified_kv_admission_commands: UnifiedKVAdmissionCommandMetadata | None = (
            None
        )
        # Producer side (§5.2): logical-to-physical page rows to install in, or
        # retire from, the peer-fetch request table. The consumer names a
        # request by its 64-bit id alone, so this table is the only place the
        # physical identity of its pages exists.
        self.unified_kv_peer_fetch_installs: dict[int, BlockIds] = {}
        self.unified_kv_peer_fetch_removals: tuple[int, ...] = ()
        # Producer request id -> engine request id of a handoff export that
        # the request's owner binding must wait for (see export_gate).
        self.unified_kv_peer_fetch_export_holds: dict[int, ReqId] = {}
        # Producer request ids whose early export hold no export will release.
        self.unified_kv_peer_fetch_export_hold_cancels: tuple[int, ...] = ()
        # Producer side: request ids whose peer-fetch binding is still live.
        # Their KV blocks back on-demand fetches for the whole decode, so the
        # NIXL lease must not reclaim them mid-decode (see base_worker's
        # expiry loop); the consumer's terminal notification ends the
        # transfer instead.
        self.unified_kv_lease_exempt: tuple[ReqId, ...] = ()
        # Producer side: requests whose final prefill chunk runs this step and
        # whose private C4A pages the workers regroup right after it.
        self.unified_kv_c4a_permutes: dict[ReqId, C4APermuteSpec] = {}

    def _add_new_req(
        self,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
    ) -> ReqMeta:
        return ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=local_block_ids,
            # P workers don't need to receive tp_size from proxy here.
            tp_size=kv_transfer_params.get("tp_size", 1),
            remote_block_size=kv_transfer_params.get("remote_block_size"),
            pp_size=int(kv_transfer_params.get("pp_size", 1)),
            pp_layer_split=str(kv_transfer_params.get("pp_layer_split", "")),
        )

    def add_new_req_to_save(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
    ):
        self.reqs_to_save[request_id] = self._add_new_req(
            local_block_ids, kv_transfer_params
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        *,
        static_warm_transfers: tuple[StaticWarmTransferSpec, ...] = (),
        initial_remote_block_ids: BlockIds | None = None,
    ):
        req = self._add_new_req(local_block_ids, kv_transfer_params)
        req.static_warm_transfers = static_warm_transfers
        req.initial_remote_block_ids = (
            tuple(tuple(group) for group in initial_remote_block_ids)
            if initial_remote_block_ids is not None
            else None
        )
        req.remote = RemoteMeta(
            block_ids=tuple(
                tuple(group) for group in kv_transfer_params["remote_block_ids"]
            ),
            engine_id=kv_transfer_params["remote_engine_id"],
            request_id=kv_transfer_params["remote_request_id"],
            host=kv_transfer_params["remote_host"],
            port=kv_transfer_params["remote_port"],
            prefill_request_id=int(kv_transfer_params.get("prefill_request_id") or 0),
            request_generation=int(kv_transfer_params.get("request_generation") or 0),
        )
        handoff = kv_transfer_params.get("unified_kv_handoff")
        if isinstance(handoff, dict):
            req.handoff_epoch = int(handoff.get("handoff_epoch") or 0)
        req.request_generation = int(
            kv_transfer_params.get("request_generation")
            or getattr(req.remote, "request_generation", 0)
        )
        self.reqs_to_recv[request_id] = req
