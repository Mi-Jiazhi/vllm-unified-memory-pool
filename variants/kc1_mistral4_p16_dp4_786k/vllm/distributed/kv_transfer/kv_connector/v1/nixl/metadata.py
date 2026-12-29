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


def _pack_dedup_int32_groups(
    groups: tuple[Any, ...] | list[Any],
) -> tuple[tuple[int, ...], tuple[bytes, ...]]:
    import array as _array
    import numpy as _np

    id_to_idx: dict[int, int] = {}
    uniq_bytes: list[bytes] = []
    group_idx: list[int] = []
    for g in groups:
        gid = id(g)
        ui = id_to_idx.get(gid)
        if ui is None:
            ui = len(uniq_bytes)
            id_to_idx[gid] = ui
            if (
                isinstance(g, _np.ndarray)
                and g.dtype == _np.int32
                and g.flags.c_contiguous
            ):
                uniq_bytes.append(g.tobytes())
            else:
                uniq_bytes.append(_array.array("i", g).tobytes())
        group_idx.append(ui)
    return tuple(group_idx), tuple(uniq_bytes)


def _unpack_dedup_int32_groups(
    packed: tuple[tuple[int, ...], tuple[bytes, ...]],
) -> tuple[Any, ...]:
    import numpy as _np

    group_idx, uniq_bytes = packed
    uniq_arrs = [_np.frombuffer(b, dtype=_np.int32) for b in uniq_bytes]
    return tuple(uniq_arrs[i] for i in group_idx)


@dataclass
class RemoteMeta:
    block_ids: tuple[Any, ...]
    host: str
    port: int
    engine_id: str
    request_id: str
    # Producer-assigned 64-bit id, unique for the producer process lifetime and
    # never reused. The consumer only stores it and hands it back, so it does
    # not need to know which physical blocks it stands for.
    prefill_request_id: int = 0
    request_generation: int = 0

    def __getstate__(self) -> tuple:
        from vllm.v1.unified_kv.handoff import vectorize_warm_meta_enabled

        if (
            self.block_ids
            and vectorize_warm_meta_enabled()
            and any(len(g) >= 32 for g in self.block_ids)
        ):
            return (
                True,
                _pack_dedup_int32_groups(self.block_ids),
                self.host,
                self.port,
                self.engine_id,
                self.request_id,
                self.prefill_request_id,
                self.request_generation,
            )
        return (
            False,
            self.block_ids,
            self.host,
            self.port,
            self.engine_id,
            self.request_id,
            self.prefill_request_id,
            self.request_generation,
        )

    def __setstate__(self, state: tuple) -> None:
        packed, bids, host, port, eid, rid, prid, rgen = state
        self.block_ids = _unpack_dedup_int32_groups(bids) if packed else bids
        self.host = host
        self.port = port
        self.engine_id = eid
        self.request_id = rid
        self.prefill_request_id = prid
        self.request_generation = rgen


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
    initial_remote_block_ids: tuple[Any, ...] | None = None
    request_generation: int = 0
    handoff_epoch: int = 0
    local_request_generation: int = 0
    # The producer's pipeline layout (kv_transfer_params); must equal ours.
    pp_size: int = 1
    pp_layer_split: str = ""

    def __getstate__(self) -> dict[str, Any]:
        from vllm.v1.unified_kv.handoff import vectorize_warm_meta_enabled

        state = self.__dict__.copy()
        if not vectorize_warm_meta_enabled():
            return state
        warm = self.static_warm_transfers
        lbi = self.local_block_ids
        lpbi = self.local_physical_block_ids
        irbi = self.initial_remote_block_ids
        if lpbi is lbi:
            state["local_physical_block_ids"] = None
            state["_ukv_phys_same"] = True
        if (
            warm
            and lbi
            and len(lbi) == len(warm)
            and all(lbi[i] is warm[i].target_block_ids for i in range(len(warm)))
        ):
            state["local_block_ids"] = None
            state["_ukv_lbi_from_warm"] = True
        elif lbi and any(len(g) >= 32 for g in lbi):
            state["local_block_ids"] = None
            state["_ukv_lbi_packed"] = _pack_dedup_int32_groups(lbi)
        if (
            warm
            and irbi is not None
            and len(irbi) == len(warm)
            and all(irbi[i] is warm[i].source_block_ids for i in range(len(warm)))
        ):
            state["initial_remote_block_ids"] = None
            state["_ukv_irbi_from_warm"] = True
        elif irbi is not None and any(len(g) >= 32 for g in irbi):
            state["initial_remote_block_ids"] = None
            state["_ukv_irbi_packed"] = _pack_dedup_int32_groups(irbi)
        if not state.get("_ukv_phys_same") and lpbi and any(len(g) >= 32 for g in lpbi):
            state["local_physical_block_ids"] = None
            state["_ukv_lpbi_packed"] = _pack_dedup_int32_groups(lpbi)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        phys_same = state.pop("_ukv_phys_same", False)
        lbi_from_warm = state.pop("_ukv_lbi_from_warm", False)
        lbi_packed = state.pop("_ukv_lbi_packed", None)
        irbi_from_warm = state.pop("_ukv_irbi_from_warm", False)
        irbi_packed = state.pop("_ukv_irbi_packed", None)
        lpbi_packed = state.pop("_ukv_lpbi_packed", None)
        self.__dict__.update(state)
        if lbi_from_warm:
            self.local_block_ids = tuple(
                tr.target_block_ids for tr in self.static_warm_transfers
            )
        elif lbi_packed is not None:
            self.local_block_ids = _unpack_dedup_int32_groups(lbi_packed)
        if phys_same:
            self.local_physical_block_ids = self.local_block_ids
        elif lpbi_packed is not None:
            self.local_physical_block_ids = _unpack_dedup_int32_groups(lpbi_packed)
        if irbi_from_warm:
            self.initial_remote_block_ids = tuple(
                tr.source_block_ids for tr in self.static_warm_transfers
            )
        elif irbi_packed is not None:
            self.initial_remote_block_ids = _unpack_dedup_int32_groups(irbi_packed)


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
        if initial_remote_block_ids is None:
            req.initial_remote_block_ids = None
        elif isinstance(initial_remote_block_ids, tuple) and (
            not initial_remote_block_ids
            or isinstance(initial_remote_block_ids[0], tuple)
            or hasattr(initial_remote_block_ids[0], "__array__")
        ):
            req.initial_remote_block_ids = initial_remote_block_ids
        else:
            req.initial_remote_block_ids = tuple(
                tuple(group) for group in initial_remote_block_ids
            )
        from vllm.v1.unified_kv.handoff import unpack_remote_block_ids

        raw_rbi = unpack_remote_block_ids(kv_transfer_params["remote_block_ids"])
        rbi_tuples = (
            raw_rbi
            if isinstance(raw_rbi, tuple)
            and (
                not raw_rbi
                or isinstance(raw_rbi[0], tuple)
                or hasattr(raw_rbi[0], "__array__")
            )
            else tuple(tuple(group) for group in raw_rbi)
        )
        req.remote = RemoteMeta(
            block_ids=rbi_tuples,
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
