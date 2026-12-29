# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base worker-side logic for the NIXL connector."""

import logging
import os
import queue
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import torch
import zmq

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    EngineTransferInfo,
    TransferTopology,
    get_current_attn_backends,
    kv_postprocess_blksize_and_layout_on_receive,
    kv_postprocess_blksize_on_receive,
    kv_postprocess_layout_on_receive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import CopyBlocksOp
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    NixlPackedLayerRegion,
    ReqId,
    ReqMeta,
    TransferHandle,
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    TPMapping,
    _is_attention_spec,
    _is_ssm_spec,
    compute_tp_mapping,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
    get_representative_spec_type,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
    derive_mamba_conv_split,
)
from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.attention.backends.utils import get_kv_cache_layout
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.unified_kv import step_report
from vllm.v1.worker.block_table import BlockTable
from vllm.v1.worker.utils import select_common_block_size

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_PAGE_HASH = os.environ.get("UNIFIED_KV_PAGE_HASH") == "1"
_PAGE_HASH_ALL = os.environ.get("UNIFIED_KV_PAGE_HASH_ALL") == "1"
# Producer: handle notifications while the step's GPU work runs instead of
# only at the next step boundary (owner binds, warm completions).
_POLL_NOTIFS_WHILE_BUSY = os.environ.get("UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY") == "1"


def page_sha256(kv_tensor: "torch.Tensor", block_id: int) -> str:
    """Hash one packed page: ``kv_tensor[block_id]`` is exactly the extent the
    NIXL per-layer path copies, so the same expression on both engines pairs
    producer bytes with consumer-received bytes.
    """
    import hashlib

    page = kv_tensor[block_id].detach().contiguous().view(torch.uint8)
    return hashlib.sha256(page.cpu().numpy().tobytes()).hexdigest()[:16]


# Bound on NIXL-lease renewals for unified-KV requests: each renewal adds
# _lease_extension (~20s), so 150 renewals bounds a leaked request's block
# hold at ~50 minutes — far beyond any decode, short of a process lifetime.
_MAX_UNIFIED_KV_LEASE_RENEWALS = 150


def pipeline_stage(worker: Any) -> tuple[int, int]:
    """``(pp_rank, pp_size)`` of a NIXL worker; one stage if it has none."""
    return getattr(worker, "pp_rank", 0), getattr(worker, "pp_size", 1)


def unified_kv_worker_rank(worker: Any) -> int:
    """A worker's rank among all of its engine's (pp, tp) workers."""
    return pipeline_stage(worker)[0] * worker.world_size + worker.tp_rank


def unified_kv_world_size(worker: Any) -> int:
    """Workers that must all acknowledge a block lifecycle decision: one
    block id spans every pipeline stage."""
    return pipeline_stage(worker)[1] * worker.world_size


class NixlBaseConnectorWorker:
    """Base implementation of Worker side methods shared by pull and push."""

    # Pipeline identity; __init__ sets the real values.
    pp_rank: int = 0
    pp_size: int = 1
    pp_layer_split: str = ""
    _nixl_lock: Any = nullcontext()

    def _compute_desc_ids(
        self,
        block_ids: BlockIds,
        dst_num_blocks: int,
        block_size_ratio: float | None,
        physical_blocks_per_logical: int,
    ) -> np.ndarray:
        """Compute NIXL descriptor IDs for given block IDs."""
        num_fa_regions = self.num_regions
        num_ssm_regions = 0
        if self._has_mamba:
            assert self._conv_decomp is not None
            # NIXL regions per SSM layer = conv sub-projections + 1 SSM temporal
            # (Mamba2/GDN: 3+1=4; Mamba1: 1+1=2).
            ssm_regions_per_layer = len(self._conv_decomp.local_conv_offsets) + 1
            num_ssm_regions = len(self.block_len_per_layer) * ssm_regions_per_layer

        num_blocks = dst_num_blocks
        if block_size_ratio is not None:
            num_blocks = int(num_blocks * block_size_ratio)
        num_fa_descs = num_fa_regions * num_blocks

        # All-attention fast path: single vectorized broadcast.
        if num_ssm_regions == 0:
            # NOTE (NickLucche) With HMA, every kv group has the same number of layers
            # and layers from different groups share the same kv tensor.
            # eg block_ids=[[1, 2], [3]]->blocks [1, 2] need to be
            # read across all regions, same for [3], but group0-group1 blocks will
            # always differ (different areas). Therefore we can just flatten the
            # block_ids and compute the descs ids for all groups at once.
            block_arr = np.concatenate(block_ids)[None, :]
            region_ids = np.arange(num_fa_regions)[:, None]
            return (region_ids * num_blocks + block_arr).flatten()

        # Compute desc ids per group using the right stride: FA descs have
        # num_blocks entries per region (kernel granularity), SSM descs have
        # logical_blocks entries per region (no kernel splitting).
        logical_blocks = num_blocks // physical_blocks_per_logical
        all_descs: list[np.ndarray] = []
        for i, group in enumerate(block_ids):
            group_arr = np.asarray(group)
            if _is_attention_spec(self._group_spec_types[i]):
                fa_region_ids = np.arange(num_fa_regions)[:, None]
                all_descs.append(
                    (fa_region_ids * num_blocks + group_arr[None, :]).flatten()
                )
            elif _is_ssm_spec(self._group_spec_types[i]):
                # NOTE (NickLucche) SSM and Attention block regions can
                # be exchanged arbitrarily by manager.  Therefore, descs
                # are laid out as:
                #   [descs_fa (all regions) | descs_ssm (all regions)].
                # num_fa_descs offset must be computed per-engine since
                # P and D can have different num_blocks (and thus
                # different FA desc counts).
                ssm_region_ids = np.arange(num_ssm_regions)[:, None]
                all_descs.append(
                    (
                        ssm_region_ids * logical_blocks
                        + group_arr[None, :]
                        + num_fa_descs
                    ).flatten()
                )
            else:
                raise ValueError(
                    f"Unknown spec type {self._group_spec_types[i]} at index {i}"
                )

        return np.concatenate(all_descs)

    def _build_local_splits_from_plan(
        self,
        plan: TPMapping,
        src_blocks_data: list[tuple[int, int, int]],
        num_fa_descs: int,
    ) -> Iterator[list[tuple[int, int, int]]]:
        """Build split handle data for P_TP > D_TP scenario.

        num_fa_descs is the boundary between FA and SSM descriptors.
        Split counts are derived from source_ranks_per_group lengths.
        FA uses rank_to_attention_slot for the slot offset;
        SSM uses the rank's positional index.
        """
        fa_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        fa_num_splits = len(plan.source_ranks_per_group[fa_idx])

        has_ssm_descs = num_fa_descs < len(src_blocks_data)
        ssm_idx = next(
            (i for i, t in enumerate(self._group_spec_types) if _is_ssm_spec(t)),
            None,
        )
        ssm_num_splits = (
            len(plan.source_ranks_per_group[ssm_idx])
            if has_ssm_descs and ssm_idx is not None
            else 0
        )

        # Per-FA-descriptor replicate flag, in _build_fa_local emission order.
        fa_desc_replicated = self._fa_desc_replicated(num_fa_descs)

        for p_idx, p_rank in enumerate(plan.all_source_ranks):
            fa_slot = plan.rank_to_attention_slot.get(p_rank, 0)

            handle: list[tuple[int, int, int]] = []
            for j, (addr, local_len, dev) in enumerate(src_blocks_data):
                if j < num_fa_descs:
                    if fa_desc_replicated[j]:
                        # REPLICATE (MLA): whole block written on every rank.
                        handle.append((addr, local_len, dev))
                    else:
                        # SPLIT (full-attn): this rank's head slice.
                        chunk = local_len // fa_num_splits
                        handle.append((addr + fa_slot * chunk, chunk, dev))
                else:
                    chunk = local_len // ssm_num_splits
                    handle.append((addr + p_idx * chunk, chunk, dev))
            yield handle

    def _fa_desc_replicated(self, num_fa_descs: int) -> list[bool]:
        """Per-FA-descriptor replicate flag, in _build_fa_local emission order
        (region-major; K then optional V per region). Length ``num_fa_descs``.
        """
        assert self.transfer_topo is not None
        n_regions = len(self.block_len_per_layer)
        if n_regions == 0 or self.num_regions == 0:
            return [False] * num_fa_descs
        nblk = num_fa_descs // self.num_regions
        virtually_split = self.transfer_topo.virtually_split_kv_in_blocks
        flags: list[bool] = []
        for i in range(n_regions):
            replicated = self._is_region_replicated(i)
            num_streams = 1 if replicated or not virtually_split else 2
            flags.extend([replicated] * (num_streams * nblk))
        assert len(flags) == num_fa_descs, (
            f"FA desc flags {len(flags)} != num_fa_descs {num_fa_descs}"
        )
        return flags

    def _is_region_replicated(self, region_idx: int) -> bool:
        """Whether region ``region_idx`` is transferred REPLICATE vs SPLIT.

        REPLICATE (MLA): identical on every rank, whole block read from one
        rank at offset 0, key-only. SPLIT (full-attn): head-sharded across TP.
        Defaults to SPLIT when the per-region map is unset (e.g. tests that set
        block_len_per_layer without register_kv_caches).
        """
        return region_idx < len(self._region_is_mla) and self._region_is_mla[region_idx]

    @staticmethod
    def _resolve_enable_prog_thread(kv_transfer_config: Any) -> bool:
        """Return whether to spawn NIXL's background shared progress thread."""
        # Consumer-only workers keep enable_prog_thread=False (and num_threads=0
        # -> single-threaded nixlUcxEngine) even when _NixlWarmPullThread is
        # enabled: _NixlWarmPullThread binds an active CUDA context and drives
        # ucp_worker_progress under _nixl_lock, whereas NIXL's contextless C++
        # shared progress thread calls ucp_worker_arm -> cuEventQuery on
        # unrecorded/null CUevents and segfaults under bursty handoffs.
        default_prog_thread = not (
            kv_transfer_config.is_kv_consumer and not kv_transfer_config.is_kv_producer
        )
        env_prog_thread = os.environ.get("VLLM_NIXL_ENABLE_PROG_THREAD")
        if env_prog_thread is not None:
            return env_prog_thread.strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
        return bool(
            kv_transfer_config.get_from_extra_config(
                "enable_prog_thread", default_prog_thread
            )
        )

    @classmethod
    def _build_nixl_agent_config(
        cls,
        kv_transfer_config: Any,
        nixl_backends: list[str],
        agent_config_cls: Any,
    ) -> Any:
        if agent_config_cls is None:
            return None
        non_ucx_backends = [b for b in nixl_backends if b != "UCX"]
        # Configure NIXL num_threads to avoid UAR exhaustion on Mellanox NICs.
        # Each UCX thread allocates UARs (doorbell pages) via DevX, and
        # excessive NIXL UAR usage can exhaust NIC UAR space. This can cause
        # components like NVSHMEM (used by DeepEP kernels) to fail during RDMA
        # initialization with "mlx5dv_devx_alloc_uar" errors.
        # Ref: https://network.nvidia.com/files/doc-2020/ethernet-adapters-programming-manual.pdf#page=63
        enable_prog_thread = cls._resolve_enable_prog_thread(kv_transfer_config)
        # When ``enable_prog_thread`` is False, NIXL's ``nixlUcxThreadPoolEngine``
        # (``num_threads > 0``) calls ``progressLoop()`` unlocked in ``getNotifs``
        # while pool worker threads simultaneously progress the single-threaded
        # ``ucp_worker_h``; ``num_threads=0`` selects single-threaded
        # ``nixlUcxEngine``, keeping every UCX call on the CUDA-bound model
        # thread with zero background threads and ``ucp_worker_arm`` unreachable.
        default_num_threads = 4 if enable_prog_thread else 0
        num_threads = kv_transfer_config.get_from_extra_config(
            "num_threads", default_num_threads
        )
        # Enable telemetry by default for NIXL 0.7.1 and above. Pass the
        # backend list on BOTH branches: upstream nixl defaults to ["UCX"] so
        # omitting it used to be equivalent, but downstream builds change that
        # default (e.g. to ["Mooncake"]), which silently registers no backend
        # and later fails register_memory with KeyError: 'UCX'.
        if len(non_ucx_backends) > 0:
            return agent_config_cls(
                enable_prog_thread=enable_prog_thread,
                backends=nixl_backends,
                capture_telemetry=True,
            )
        return agent_config_cls(
            enable_prog_thread=enable_prog_thread,
            num_threads=num_threads,
            backends=nixl_backends,
            capture_telemetry=True,
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        nixl_wrapper_cls = NixlWrapper
        if nixl_wrapper_cls is None:
            logger.error("NIXL is not available")
            raise RuntimeError("NIXL is not available")
        logger.info("Initializing NIXL wrapper")
        logger.info("Initializing NIXL worker %s", engine_id)

        # Config.
        self.vllm_config = vllm_config
        # mypy will complain on re-assignment otherwise.
        self.block_size: int = cast(int, vllm_config.cache_config.block_size)

        if vllm_config.kv_transfer_config is None:
            raise ValueError("kv_transfer_config must be set for NixlConnector")
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self._unified_kv_admission_commands = {}
        self._unified_kv_admission_results = []
        self._unified_kv_staged_candidates = []
        self._unified_kv_staged_candidate_by_identity = {}
        self._unified_kv_worker_step = 0
        self._unified_kv_active_generations = {}
        self._unified_kv_retired_generations = {}
        self._unified_kv_warm_releases = {}

        self.nixl_backends = vllm_config.kv_transfer_config.get_from_extra_config(
            "backends", ["UCX"]
        )
        kv_lease_duration: int = vllm_config.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", 30
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._lease_extension = kv_lease_duration * 2 // 3
        # Unified-KV lease renewal: request ids whose peer-fetch binding is
        # still live (refreshed from scheduler metadata each step) and how
        # many times each has been renewed past its original lease. See
        # get_finished's expiry loop.
        self._unified_kv_lease_exempt: set[str] = set()
        self._unified_kv_lease_renewals: dict[str, int] = {}

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(g.kv_cache_spec, FullAttentionSpec)
                for g in kv_cache_config.kv_cache_groups
            )
        )
        self.kv_cache_config = kv_cache_config
        self._layer_specs = {
            layer: group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            for layer in group.layer_names
        }
        self.hma_group_size = len(kv_cache_config.kv_cache_tensors)

        # ---- Model state (derived from model config) ----
        mamba_ssm_size = (0, 0)
        # Conv state sub-projection decomposition (None when no Mamba).
        # The transfer requires DS (dim, state_len) conv layout so that
        # conv sub-projections are contiguous in memory.
        self._conv_decomp: MambaConvSplitInfo | None = None
        self._has_mamba = any(
            isinstance(g.kv_cache_spec, MambaSpec)
            for g in kv_cache_config.kv_cache_groups
        )
        if self._has_mamba:
            assert self._is_hma_required
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            assert is_conv_state_dim_first(), (
                "3-read Mamba conv transfer requires DS conv state layout. "
                "Set VLLM_SSM_CONV_STATE_LAYOUT=DS"
            )
            mamba_spec = next(
                spec
                for spec in self._layer_specs.values()
                if isinstance(spec, MambaSpec)
            )
            self._conv_decomp = derive_mamba_conv_split(
                mamba_spec,
                vllm_config.parallel_config.tensor_parallel_size,
            )
            mamba_ssm_size = self._conv_decomp.ssm_sizes
        self._mamba_ssm_size = mamba_ssm_size

        # Agent.
        config = self._build_nixl_agent_config(
            vllm_config.kv_transfer_config,
            self.nixl_backends,
            nixl_agent_config,
        )
        self.nixl_wrapper = nixl_wrapper_cls(str(uuid.uuid4()), config)
        # Map of engine_id -> {rank0: agent_name0, rank1: agent_name1..}.
        self._remote_agents: dict[EngineId, dict[int, str]] = defaultdict(dict)

        # Metadata.
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.world_size = get_tensor_model_parallel_world_size()
        # P and D split the model's layers the same way and pair stage by
        # stage: this worker only ever talks to the same stage of a peer, so
        # the per-engine tables below stay keyed by the peer's TP rank.
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group if self.pp_size > 1 else 0
        self.pp_layer_split = getattr(kv_cache_config, "pp_layer_split", "")
        # Address of this engine's own handshake listener (started by its
        # scheduler). Pull-mode handshakes are always consumer-initiated, so a
        # producer that needs to reach a consumer back (e.g. to answer a peer
        # fetch registration) has no other way to learn this engine's address
        # to hand to the peer than to compute it the same way the scheduler
        # did.
        self.side_channel_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        self.side_channel_port = (
            envs.VLLM_NIXL_SIDE_CHANNEL_PORT
            + vllm_config.parallel_config.data_parallel_index
        )

        self.num_blocks = kv_cache_config.num_blocks
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False

        # KV Caches and nixl tracking data.
        self.device_type = current_platform.device_type
        self.kv_buffer_device: str = vllm_config.kv_transfer_config.kv_buffer_device
        if self.device_type not in _NIXL_SUPPORTED_DEVICE:
            raise RuntimeError(f"{self.device_type} is not supported.")
        elif self.kv_buffer_device not in _NIXL_SUPPORTED_DEVICE[self.device_type]:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self._packed_kv_storage: torch.UntypedStorage | None = None
        self._c4a_permute_state: tuple[Any, Any, dict[str, Any]] | None = None
        self._pending_c4a_swaps: dict[str, Any] = {}
        self._pending_c4a_swap_pfids: set[int] = set()
        self._pending_c4a_swaps_lock = threading.Lock()
        self._c4a_swap_stream: Any = None
        self._c4a_swap_shm: Any = None
        self._c4a_swap_wait_queue: queue.Queue[Any] | None = None
        self._c4a_swap_waiter_thread: threading.Thread | None = None

        # cpu kv buffer for xfer
        # used when device memory can not be registered under nixl
        self.host_xfer_buffers: dict[str, torch.Tensor] = {}
        if self.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = self.kv_buffer_device == "cpu"

        # reserve different cores for start_load_kv() from model_forward()
        if self.device_type == "cpu":
            numa_core_list = current_platform.discover_numa_topology()
            # setup one last core in each numa for kv transfer.
            rsv_cores_for_kv = [
                max(each_numa_core_list) for each_numa_core_list in numa_core_list
            ]

            if rsv_cores_for_kv:
                if not hasattr(os, "sched_setaffinity"):
                    raise NotImplementedError(
                        "os.sched_setaffinity is not available on this platform"
                    )
                os.sched_setaffinity(0, rsv_cores_for_kv)

        # support for oot platform which can't register nixl memory
        # type based on kv_buffer_device
        nixl_memory_type = current_platform.get_nixl_memory_type()
        if nixl_memory_type is None:
            if self.kv_buffer_device in ["cuda", "xpu"]:
                nixl_memory_type = "VRAM"
            elif self.kv_buffer_device == "cpu":
                nixl_memory_type = "DRAM"
        if nixl_memory_type is None:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.nixl_memory_type = nixl_memory_type

        # Note: host xfer buffer ops when use_host_buffer is True
        self.copy_blocks: CopyBlocksOp | None = None

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        self.device_id: int = 0
        # Current rank may pull from multiple remote TP workers.
        # EngineId, dict[int, list[int]] -> engine_id, tp_rank, base_addr_for_layer
        self.kv_caches_base_addr = defaultdict[EngineId, dict[int, list[int]]](dict)

        # Number of NIXL regions. Currently one region per cache
        # (so 1 per layer for MLA, otherwise 2 per layer)
        self.num_regions = 0

        # nixl_prepped_dlist_handle.
        self.src_xfer_handles_by_block_size: dict[int, int] = {}
        # Populated dynamically during handshake based on remote configuration.
        # Keep track of regions at different tp_ratio values. tp_ratio->handles
        self.src_xfer_handles_by_tp_ratio: dict[int, list[int]] = {}
        # Map of engine_id -> {tp_rank: nixl_prepped_dlist_handle (int)}.
        self.dst_xfer_side_handles = defaultdict[EngineId, dict[int, int]](dict)
        # Packed per-layer page descriptors are distinct from the full-frame
        # descriptors above. Demand fetch must never use a producer block id to
        # index the decode-local KV pool.
        self.local_packed_layer_regions: dict[str, NixlPackedLayerRegion] = {}
        # Per remote engine: whether its packed block stride equals ours. Only
        # the whole-block transfer path requires it (see
        # _validate_remote_agent_handshake).
        self._packed_stride_matches: dict[str, bool] = {}
        self.local_packed_layer_xfer_handle: int | None = None
        self._staging_local_dlist_handles: list[int] = []
        self.remote_packed_layer_regions = defaultdict[
            EngineId, dict[int, dict[str, NixlPackedLayerRegion]]
        ](dict)
        self.remote_packed_layer_xfer_handles = defaultdict[EngineId, dict[int, int]](
            dict
        )
        # Reentrant lock serializing nixl_wrapper calls across handshake,
        # model thread, and the background warm-pull thread.
        self._nixl_lock = threading.RLock()

        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        self._registered_descs: list[Any] = []

        # In progress transfers.
        # [req_id -> list[handle]]
        self._recving_metadata: dict[ReqId, ReqMeta] = {}
        self._recving_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        # Track the expiration time of requests that are waiting to be sent.
        self._reqs_to_send: dict[ReqId, float] = {}
        # Set of requests that have been part of a batch, regardless of status.
        self._reqs_to_process: set[ReqId] = set()

        # Invalid blocks from failed NIXL operations (thread-safe queue of block ids)
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        # requests that skipped transfer (handshake or transfer failures)
        # Uses Queue for thread-safe cross-thread coordination with the
        # background handshake thread, matching the _ready_requests pattern.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()

        # Handshake metadata of this worker for NIXL transfers.
        self.xfer_handshake_metadata: NixlHandshakePayload | None = None
        # Background thread for initializing new NIXL handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # NIXL is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-nixl-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[EngineId, Future[dict[int, str]]] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()

        # TTL-based eviction of stale remote engine state.
        self._engine_last_active: dict[EngineId, float] = {}
        self._engine_ttl: float = vllm_config.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 3600.0
        )

        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config

        self.use_mla = self.model_config.use_mla

        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        self.attn_backends = get_current_attn_backends(vllm_config)
        self.backend_name = self.attn_backends[0].get_name()

        self.kv_cache_layout = get_kv_cache_layout()
        self.host_buffer_kv_cache_layout = self.kv_cache_layout
        logger.info(
            "Detected attention backend(s) %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.info("Detected kv cache layout %s", self.kv_cache_layout)

        # lazy initialized in register_kv_caches
        self.compat_hash: str | None = None
        self.transfer_topo: TransferTopology | None = None

        # With heterogeneous TP, P must wait for all assigned D TP workers to
        # finish reading before safely freeing the blocks.
        self.consumer_notification_counts_by_req = defaultdict[ReqId, int](int)
        self.xfer_stats = NixlKVConnectorStats()

        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        # Unwrap UniformTypeKVCacheSpecs to get the representative spec type
        self._group_spec_types = tuple(
            get_representative_spec_type(g.kv_cache_spec)
            for g in self.kv_cache_config.kv_cache_groups
        )

        # Per-region MLA flag, 1:1 with block_len_per_layer. True -> REPLICATE
        # (MLA), False -> SPLIT (head-sharded full-attn). Mixed only for models
        # combining both (e.g. GQA main + MLA Eagle-3 draft).
        self._region_is_mla = list[bool]()

        # Enable different block lengths for different layers *only* when MLA is used.
        # This is not used for SSM layers, which use the counterpart `mamba_ssm_size`.
        self.block_len_per_layer = list[int]()

        # Per-engine TP mappings. Generated during handshake.
        self.tp_mappings: dict[EngineId, TPMapping] = {}

        self.enforce_compat_hash = self.kv_transfer_config.get_from_extra_config(
            "enforce_handshake_compat", True
        )

    def _sync_block_size_with_kernel(self) -> None:
        backends = get_current_attn_backends(self.vllm_config)
        kernel_block_size = select_common_block_size(self.block_size, backends)
        # Number of blocks not accounting for kernel block mismatches
        self._logical_num_blocks = self.num_blocks
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size
            self.num_blocks *= self._physical_blocks_per_logical_kv_block

    def _nixl_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
    ) -> dict[int, str]:
        """Do a NIXL handshake with a remote instance."""

        # the first time we connect to a remote agent.
        # be careful, the handshake happens in a background thread.
        # it does not have an active cuda context until any cuda runtime
        # call is made. when UCX fails to find a valid cuda context, it will
        # disable any cuda ipc communication, essentially disabling any NVLink
        # communication.
        # when we are using device buffers, we need to set the device
        # explicitly to make sure the handshake background thread has a valid
        # cuda context.
        if not self.use_host_buffer:
            current_platform.set_device(self.device_id)

        # When target instance TP > local TP, we need to perform multiple
        # handshakes. Do it in a single background job for simplicity.
        # Regardless, only handshake with the remote TP rank(s) that current
        # local rank will read from. Note that With homogeneous TP,
        # this happens to be the same single rank_i.
        assert self.transfer_topo is not None
        p_remote_ranks = self.transfer_topo.handshake_target_ranks(remote_tp_size)
        remote_rank_to_agent_name = {}
        path = make_zmq_path("tcp", host, port)
        remote_pp_rank = self.pp_rank
        if self.pp_size > 1 and os.environ.get("UNIFIED_KV_DEBUG_CROSS_PP_PAIRING"):
            # Test only: ask for the next stage's workers, which the pipeline
            # identity check below must refuse.
            remote_pp_rank = (self.pp_rank + 1) % self.pp_size

        with zmq_ctx(zmq.REQ, path) as sock:
            for remote_rank in p_remote_ranks:
                logger.debug(
                    "Querying metadata on path: %s at remote pp rank %s, tp rank %s",
                    path,
                    remote_pp_rank,
                    remote_rank,
                )

                start_time = time.perf_counter()
                # Send query for the request. A single-stage engine keeps the
                # two-field form.
                msg = msgspec.msgpack.encode(
                    (GET_META_MSG, remote_rank)
                    if self.pp_size == 1
                    else (GET_META_MSG, remote_pp_rank, remote_rank)
                )
                # Set receive timeout to 5 seconds to avoid hanging on dead server
                sock.setsockopt(zmq.RCVTIMEO, 5000)  # milliseconds
                sock.send(msg)
                handshake_bytes = sock.recv()
                if not handshake_bytes:
                    raise RuntimeError(
                        f"Remote engine at {path} has no worker at pipeline "
                        f"stage {remote_pp_rank}, TP rank {remote_rank}: P "
                        "and D must use the same pipeline and tensor "
                        "parallel sizes."
                    )

                # Decode handshake payload to get compatibility hash
                handshake_decoder = msgspec.msgpack.Decoder(NixlHandshakePayload)
                try:
                    handshake_payload = handshake_decoder.decode(handshake_bytes)
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    raise RuntimeError(
                        f"Failed to decode NixlHandshakePayload. This likely indicates "
                        f"an incompatibility between connector version. Error: {e}"
                    ) from e

                got_metadata_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: get metadata took: %s",
                    got_metadata_time - start_time,
                )

                # Check compatibility hash BEFORE decoding agent metadata
                assert self.compat_hash is not None
                if (
                    self.enforce_compat_hash
                    and handshake_payload.compatibility_hash != self.compat_hash
                ):
                    raise RuntimeError(
                        f"NIXL compatibility hash mismatch. "
                        f"Local: {self.compat_hash}, "
                        f"Remote: {handshake_payload.compatibility_hash}. "
                        f"Prefill and decode instances have incompatible "
                        f"configurations. This may be due to: different vLLM versions,"
                        f" models, dtypes, KV cache layouts, attention backends, etc. "
                        f"Both instances must use identical configurations."
                        f"Disable this check using "
                        f'--kv-transfer-config \'{{"kv_connector_extra_config": '
                        f'{{"enforce_handshake_compat": false}}}}\''
                    )

                logger.info(
                    "NIXL compatibility check passed (hash: %s)",
                    handshake_payload.compatibility_hash,
                )

                # Decode agent metadata
                metadata_decoder = msgspec.msgpack.Decoder(NixlAgentMetadata)
                try:
                    metadata = metadata_decoder.decode(
                        handshake_payload.agent_metadata_bytes
                    )
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    # This should not happen if hash matched
                    raise RuntimeError(
                        f"Failed to decode NixlAgentMetadata. Error: {e}"
                    ) from e

                # Ensure engine id matches.
                if metadata.engine_id != expected_engine_id:
                    raise RuntimeError(
                        f"Remote NIXL agent engine ID mismatch. "
                        f"Expected {expected_engine_id},"
                        f"received {metadata.engine_id}."
                    )
                self._validate_remote_pipeline_stage(metadata)

                # Register Remote agent.
                remote_agent_name = self.add_remote_agent(
                    metadata, remote_rank, remote_tp_size
                )
                setup_agent_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: add agent took: %s",
                    setup_agent_time - got_metadata_time,
                )
                remote_rank_to_agent_name[remote_rank] = remote_agent_name
        return remote_rank_to_agent_name

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """
        Initialize transfer buffer in CPU mem for accelerators
        NOT directly supported by NIXL (e.g., tpu)
        """
        xfer_buffers: dict[str, torch.Tensor] = {}
        inv_order = [0, 1, 3, 2, 4]
        try:
            for layer_name, kv_cache in kv_caches.items():
                kv_shape = kv_cache.shape
                kv_dtype = kv_cache.dtype
                permute_shape = False
                if (
                    self.kv_cache_layout == "NHD"
                    and self.vllm_config.kv_transfer_config is not None
                    and self.vllm_config.kv_transfer_config.enable_permute_local_kv
                ):
                    logger.info_once(
                        "'enable_permute_local_kv' flag is enabled while "
                        "device KV Layout is NHD. Init host buffer with"
                        " HND to better support Decode/Prefill TP_ratio > 1."
                    )
                    # Since NHD will not support Decode/Prefill TP_ratio > 1,
                    # we can leverage host_buffer for permute
                    self.host_buffer_kv_cache_layout = "HND"
                    kv_shape = (
                        tuple(kv_shape[i] for i in inv_order)
                        if not self.use_mla
                        else kv_shape
                    )
                    permute_shape = not self.use_mla

                xfer_buffers[layer_name] = torch.empty(
                    kv_shape, dtype=kv_dtype, device="cpu"
                )
                if permute_shape:
                    xfer_buffers[layer_name] = xfer_buffers[layer_name].permute(
                        inv_order
                    )
        except MemoryError as e:
            logger.error("NIXLConnectorWorker gets %s.", e)
            raise

        self.host_xfer_buffers = xfer_buffers

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Assign copy (d2h, h2d) operations when host buffer is used."""
        # Set a no-op if the host buffer is not cpu.
        if self.kv_buffer_device != "cpu":
            return
        # Set a no-op if self.device_type is 'cpu'.
        if self.device_type == "cpu":
            return
        assert self.use_host_buffer
        self.copy_blocks = copy_operation

    def _log_failure(
        self,
        failure_type: str,
        req_id: str | None,
        msg: str = "",
        error: Exception | None = None,
        meta: ReqMeta | None = None,
        **extra_context,
    ):
        """Log transfer failure with structured context for easier debugging."""
        context: dict[str, Any] = {
            "failure_type": failure_type,
            "request_id": req_id,
            "engine_id": self.engine_id,
        }
        if meta is None and req_id is not None:
            # Try to get metadata from in progress transfers when not provided
            meta = self._recving_metadata.get(req_id)

        if meta and meta.remote:
            context.update(
                {
                    "remote_engine_id": meta.remote.engine_id,
                    "remote_request_id": meta.remote.request_id,
                    "remote_host": meta.remote.host,
                    "remote_port": meta.remote.port,
                    "num_local_blocks": sum(
                        len(group) for group in meta.local_block_ids
                    ),
                    "num_remote_blocks": sum(
                        len(group) for group in meta.remote.block_ids
                    ),
                    "local_block_ids_sample": meta.local_block_ids[0][:10]
                    if meta.local_block_ids
                    else [],
                }
            )

        context.update(extra_context)
        if msg:
            failure_type = f"{failure_type}. {msg}"

        logger.error(
            "NIXL transfer failure: %s | Context: %s",
            failure_type,
            context,
            exc_info=error is not None,
            stacklevel=2,
        )

    def _ensure_handshake(
        self,
        engine_id: EngineId,
        host: str,
        port: int,
        tp_size: int,
    ) -> Future[dict[int, str]] | None:
        """
        Ensure a handshake is in-flight (or already done) for *engine_id*.

        Returns the ``Future`` if a handshake is pending (or was just
        started), or ``None`` if the handshake already completed
        successfully.  Callers can attach per-request callbacks to the
        returned future.
        Failures to handshake are logged and the request is marked as failed.
        """
        self._evict_stale_engines()
        with self._handshake_lock:
            if engine_id in self._remote_agents:
                return None
            fut = self._handshake_futures.get(engine_id)
            if fut is not None:
                return fut
            fut = self._handshake_initiation_executor.submit(
                self._nixl_handshake,
                host,
                port,
                tp_size,
                engine_id,
            )
            self._handshake_futures[engine_id] = fut

            def done_callback(f: Future[dict[int, str]], eid=engine_id):
                with self._handshake_lock:
                    del self._handshake_futures[eid]
                    try:
                        self._remote_agents[eid] = f.result()
                        self._engine_last_active[eid] = time.perf_counter()
                    except Exception as e:
                        self._log_failure(
                            failure_type="handshake_setup_failed",
                            req_id=None,
                            error=e,
                            remote_engine_id=eid,
                        )

            fut.add_done_callback(done_callback)
            return fut

    def _background_nixl_handshake(
        self, req_id: str, remote_engine_id: EngineId, meta: ReqMeta
    ):
        # Do NIXL handshake in background and add to _ready_requests when done.
        assert meta.remote is not None
        fut = self._ensure_handshake(
            remote_engine_id,
            meta.remote.host,
            meta.remote.port,
            meta.tp_size,
        )
        if fut is None:
            # Already handshaked — only happens if caller does not pre-check.
            self._ready_requests.put((req_id, meta))
            return

        # Check handshake success before proceeding with request.
        def request_ready(f: Future[Any], entry=(req_id, meta)):
            try:
                f.result()
                self._ready_requests.put(entry)
            except Exception as e:
                self._log_failure(
                    failure_type="handshake_failed",
                    req_id=req_id,
                    error=e,
                    meta=meta,
                )
                self._handle_failed_transfer(req_id, None)

        fut.add_done_callback(request_ready)

    def register_cross_layers_kv_caches(self, kv_cache: torch.Tensor) -> None:
        """Register a cross-layers KV cache tensor with NIXL.

        `use_uniform_kv_cache()` guarantees a single KV cache group whose
        layers all share the same `AttentionSpec`, so any layer name from
        `_layer_specs` yields the correct per-layer spec for `page_size_bytes`.
        """
        first_layer = next(iter(self._layer_specs))
        # Forwarding a real layer name rather than a synthetic key
        self.register_kv_caches({first_layer: kv_cache})

    def _build_packed_layer_regions(
        self,
        kv_caches: dict[str, torch.Tensor],
        storage: torch.UntypedStorage,
        frame_stride_bytes: int,
    ) -> tuple[NixlPackedLayerRegion, ...]:
        tensor_layouts = {
            layer_name: (tensor.offset, tensor.block_stride)
            for tensor in self.kv_cache_config.kv_cache_tensors
            if tensor.block_stride > 0
            for layer_name in tensor.shared_by
        }
        namespace_by_layer = {
            layer_name: namespace_id
            for namespace_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for layer_name in group.layer_names
        }
        base_addr = storage.data_ptr()
        candidates: list[tuple[int, str, Any, int]] = []
        for layer_name, spec in self._layer_specs.items():
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[layer_name]
            if layer_name not in tensor_layouts or layer_name not in kv_caches:
                continue
            if not hasattr(spec, "real_page_size_bytes"):
                continue
            offset, configured_stride = tensor_layouts[layer_name]
            if configured_stride != frame_stride_bytes:
                raise RuntimeError(
                    f"Unified KV NIXL: layer {layer_name!r} frame stride "
                    f"{configured_stride} != packed allocation stride "
                    f"{frame_stride_bytes}."
                )
            namespace_id = namespace_by_layer[layer_name]
            candidates.append((namespace_id, layer_name, spec, offset))

        regions: list[NixlPackedLayerRegion] = []
        for ordinal, (namespace_id, layer_name, spec, offset) in enumerate(
            sorted(candidates)
        ):
            cache = kv_caches[layer_name]
            payload_bytes = int(spec.real_page_size_bytes)
            slot_bytes = int(spec.page_size_bytes)
            actual_offset = cache.data_ptr() - base_addr
            actual_stride = cache.stride(0) * cache.element_size()
            if actual_offset != offset:
                raise RuntimeError(
                    f"Unified KV NIXL: layer {layer_name!r} data offset "
                    f"{actual_offset} != configured offset {offset}."
                )
            if actual_stride != frame_stride_bytes:
                raise RuntimeError(
                    f"Unified KV NIXL: layer {layer_name!r} tensor stride "
                    f"{actual_stride} != packed frame stride {frame_stride_bytes}."
                )
            if payload_bytes > slot_bytes or offset + slot_bytes > frame_stride_bytes:
                raise RuntimeError(
                    f"Unified KV NIXL: invalid packed geometry for {layer_name!r}: "
                    f"payload={payload_bytes}, slot={slot_bytes}, offset={offset}, "
                    f"frame_stride={frame_stride_bytes}."
                )
            if (
                getattr(spec, "model_version", None) == "deepseek_v4"
                and spec.storage_block_size == 16
                and (payload_bytes, slot_bytes) != (9344, 9792)
            ):
                raise RuntimeError(
                    f"Unified KV NIXL: DeepSeek V4 page16 geometry for "
                    f"{layer_name!r} must be payload=9344/slot=9792, got "
                    f"{payload_bytes}/{slot_bytes}."
                )
            regions.append(
                NixlPackedLayerRegion(
                    layer_name=layer_name,
                    namespace_id=namespace_id,
                    region_ordinal=ordinal,
                    payload_bytes=payload_bytes,
                    slot_bytes=slot_bytes,
                    frame_stride_bytes=frame_stride_bytes,
                    layer_offset_bytes=offset,
                    num_blocks=self.num_blocks,
                )
            )
        return tuple(regions)

    @staticmethod
    def _build_packed_layer_blocks(
        base_addr: int,
        device_id: int,
        regions: tuple[NixlPackedLayerRegion, ...],
    ) -> list[tuple[int, int, int]]:
        return [
            (
                base_addr
                + block_id * region.frame_stride_bytes
                + region.layer_offset_bytes,
                region.payload_bytes,
                device_id,
            )
            for region in regions
            for block_id in range(region.num_blocks)
        ]

    def _register_packed_kv_cache(
        self,
        storage: torch.UntypedStorage,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Register a packed KV cache as a single NIXL region.

        The packed allocation interleaves all layers per block, so each
        block_stride-byte chunk is one logical block.  We register 1
        NIXL region and create 1 descriptor per block.
        """
        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.world_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            tensor_shape=None,
            is_mamba=self._has_mamba,
            pp_rank=self.pp_rank,
        )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config,
            self.backend_name,
            self.transfer_topo.cross_layers_blocks,
        )

        total_size = storage.nbytes()
        block_stride = total_size // self.num_blocks
        base_addr = storage.data_ptr()
        device_id = storage.device.index
        assert device_id is not None

        logger.info(
            "Registering packed KV cache: total_size=%s, block_stride=%s, "
            "num_blocks=%s, num_regions=1",
            total_size,
            block_stride,
            self.num_blocks,
        )

        self.device_id = device_id
        caches_data = [(base_addr, total_size, self.device_id, "")]
        packed_layer_regions = self._build_packed_layer_regions(
            kv_caches, storage, block_stride
        )
        self.local_packed_layer_regions = {
            region.layer_name: region for region in packed_layer_regions
        }

        self.block_len_per_layer = [block_stride]
        self.num_regions = 1
        self.num_descs = self.num_blocks
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = [base_addr]

        with self._nixl_lock:
            descs = self.nixl_wrapper.get_reg_descs(caches_data, self.nixl_memory_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        self._registered_descs.append(descs)

        self.dst_num_blocks[self.engine_id] = self.num_blocks

        self.src_xfer_handles_by_block_size[self.block_size], (self.src_blocks_data) = (
            self.register_local_xfer_handler(self.block_size)
        )
        packed_layer_blocks = self._build_packed_layer_blocks(
            base_addr, self.device_id, packed_layer_regions
        )
        if packed_layer_blocks:
            with self._nixl_lock:
                layer_descs = self.nixl_wrapper.get_xfer_descs(
                    packed_layer_blocks, self.nixl_memory_type
                )
                self.local_packed_layer_xfer_handle = self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT", layer_descs
                )

        with self._nixl_lock:
            raw_agent_meta = self.nixl_wrapper.get_agent_metadata()
        agent_metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=raw_agent_meta,
            device_id=self.device_id,
            kv_caches_base_addr=(
                self.kv_caches_base_addr[self.engine_id][self.tp_rank]
            ),
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            kv_cache_layout=self.kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=(
                self._physical_blocks_per_logical_kv_block
            ),
            packed_layer_regions=packed_layer_regions,
            archive_protocol_version=(1 if getattr(self, "_archive", None) else 0),
            apc_restore=self._serves_apc_restore(),
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            pp_layer_split=self.pp_layer_split,
        )
        assert self.compat_hash is not None
        encoder = msgspec.msgpack.Encoder()
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encoder.encode(agent_metadata),
        )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in nixl."""

        # Detect packed allocation: all tensors are strided views into the
        # same backing storage (different data_ptr but same storage).
        # This happens with DSv4-style contiguous per-block packing.
        if len(kv_caches) > 1 and not self._has_mamba:
            storage = next(iter(kv_caches.values())).untyped_storage()
            storage_ptrs = {
                cache.untyped_storage().data_ptr() for cache in kv_caches.values()
            }
            data_ptrs = {cache.data_ptr() for cache in kv_caches.values()}
            if len(storage_ptrs) == 1 and len(data_ptrs) > 1:
                self._register_packed_kv_cache(storage, kv_caches)
                self.device_kv_caches = kv_caches
                self._packed_kv_storage = storage
                self._init_unified_kv_c4a_permutation()
                self._check_unified_kv_row_engine()
                self._warm_unified_kv_restore_copy()
                return

        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.world_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            # SSM States come in tuples (ssm, conv)
            tensor_shape=next(iter(kv_caches.values())).shape
            if not self._has_mamba
            else None,
            is_mamba=self._has_mamba,
            pp_rank=self.pp_rank,
        )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config, self.backend_name, self.transfer_topo.cross_layers_blocks
        )

        if self.use_host_buffer:
            self.initialize_host_xfer_buffer(kv_caches=kv_caches)
            assert len(self.host_xfer_buffers) == len(kv_caches), (
                f"host_buffer: {len(self.host_xfer_buffers)}, "
                f"kv_caches: {len(kv_caches)}"
            )
            xfer_buffers = self.host_xfer_buffers
        else:
            xfer_buffers = kv_caches
            assert not self.host_xfer_buffers, (
                "host_xfer_buffer should not be initialized when "
                f"kv_buffer_device is {self.kv_buffer_device}"
            )

        logger.info(
            "Registering KV_Caches. use_mla: %s, kv_buffer_device: %s, "
            "use_host_buffer: %s",
            self.use_mla,
            self.kv_buffer_device,
            self.use_host_buffer,
        )

        caches_data = []
        # With hybrid allocator, layers can share a kv cache tensor
        seen_base_addresses = []

        # Note(tms): I modified this from the original region setup code.
        # K and V are now in different regions. Advantage is that we can
        # elegantly support MLA and any cases where the K and V tensors
        # are non-contiguous (it's not locally guaranteed that they will be)
        # Disadvantage is that the encoded NixlAgentMetadata is now larger
        # (roughly 8KB vs 5KB).
        # Conversely for FlashInfer, K and V are registered in the same region
        # to better exploit the memory layout (ie num_blocks is the first dim).
        tensor_size_bytes = None

        for layer_name, cache_or_caches in xfer_buffers.items():
            # NOTE (NickLucche) Hybrid SSM models assume a layout that is similar to
            # that of FI, with block laid out as in `get_backend_aware_kv_block_len`.
            # However, physical page_size may differ when kernel requires a specific
            # block size. This leads to SSM and FA layers having different num_blocks.
            # `_physical_blocks_per_logical_kv_block` ratio is used to adjust for this.
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s as no KVCache spec is present. "
                    "This is likely because the layer is sharing its KV cache",
                    layer_name,
                )
                continue
            if isinstance(layer_spec, UniformTypeKVCacheSpecs):
                # MLA DSv32 Indexer case: UniformTypeKVCacheSpecs merges kv_cache_specs
                layer_spec = layer_spec.kv_cache_specs[layer_name]
            cache_list = self.transfer_topo.get_transfer_cache_regions(
                cache_or_caches, layer_spec
            )
            # `layer_spec.page_size_bytes` only accounts for logical page_size, that is
            # the page_size assuming constant `self._logical_num_blocks`.
            physical_page_size = (
                layer_spec.page_size_bytes
                if isinstance(layer_spec, MambaSpec)
                else layer_spec.page_size_bytes
                // self._physical_blocks_per_logical_kv_block
            )
            # For when registering multiple tensors eg K/V in separate regions.
            physical_page_size = physical_page_size // len(cache_list)
            if self.transfer_topo._cross_layers_blocks:
                # When cross-layers blocks are used, multiply by number of layers
                physical_page_size = physical_page_size * len(
                    self.kv_cache_config.kv_cache_tensors
                )
            num_blocks = (
                self._logical_num_blocks
                if isinstance(layer_spec, MambaSpec)
                else self.num_blocks
            )
            # `page_size` accounts for physical blocks, st KVCache is always
            # [`num_blocks` * `page_size`]
            curr_tensor_size_bytes = num_blocks * physical_page_size

            # TODO (NickLucche) we could eventually unify how we handle FA/FI regions,
            # registering a single tensor for both K/V and splitting logically like FI.
            for cache in cache_list:
                base_addr = cache.data_ptr()
                if base_addr in seen_base_addresses:
                    # NOTE (NickLucche) HMA employs memory pooling to share tensors
                    # across groups. This results in skipping all tensors but the ones
                    # pointed to by group0. Also, generally we will have more blocks
                    # per tensor but fewer regions.
                    logger.debug("Skipping %s because it's already seen", layer_name)
                    continue
                logger.debug(
                    "Registering layer %s with cache shape: %s", layer_name, cache.shape
                )
                seen_base_addresses.append(base_addr)
                # Only record non-Mamba page sizes.
                if isinstance(layer_spec, MambaSpec):
                    self.block_len_per_layer.append(
                        physical_page_size // self._physical_blocks_per_logical_kv_block
                    )
                else:
                    self.block_len_per_layer.append(physical_page_size)
                is_mla_region = isinstance(
                    layer_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
                )
                self._region_is_mla.append(is_mla_region)

                if not is_mla_region:
                    if tensor_size_bytes is None:
                        tensor_size_bytes = curr_tensor_size_bytes
                    assert tensor_size_bytes == curr_tensor_size_bytes, (
                        "All non-MLA kv cache tensors must have the same size"
                    )

                if cache.shape[0] != num_blocks:
                    raise AssertionError(
                        "All kv cache tensors must have the same number of "
                        f"blocks; layer={layer_name}, "
                        f"expected_num_blocks={num_blocks}, "
                        f"cache_shape={tuple(cache.shape)}, "
                        f"cache_stride={tuple(cache.stride())}, "
                        f"layer_spec={type(layer_spec).__name__}, "
                        f"backend={self.backend_name}, "
                        "all_backends="
                        f"{[backend.get_name() for backend in self.attn_backends]}, "
                        f"kv_cache_layout={self.kv_cache_layout}, "
                        "blocks_first="
                        f"{self.transfer_topo.is_kv_layout_blocks_first}"
                    )

                # Need to make sure the device ID is non-negative for NIXL,
                # Torch uses -1 to indicate CPU tensors.
                self.device_id = max(cache.get_device(), 0)
                caches_data.append(
                    (base_addr, curr_tensor_size_bytes, self.device_id, "")
                )

        logger.debug(
            "Different block lengths collected: %s", set(self.block_len_per_layer)
        )
        assert (
            len(self.block_len_per_layer)
            == len(seen_base_addresses)
            == len(self._region_is_mla)
        )

        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = seen_base_addresses
        self.num_regions = len(caches_data)

        if self.transfer_topo.virtually_split_kv_in_blocks:
            # NOTE (NickLucche) When FlashInfer is used, memory is registered
            # with joint KV for each block. This minimizes the overhead in
            # registerMem allowing faster descs queries. In order to be able to
            # split on kv_heads dim as required by heterogeneous TP, one must
            # be able to index K/V separately. Hence we double the number
            # of 'virtual' regions here and halve `block_len` below.
            # Similarly for Mamba layers, we register SSM+Conv as a single region and
            # then duplicate it logically to be able to index SSM/Conv separately.
            # Exception: key-only REPLICATE regions (MLA) have no V half, so
            # they contribute a single desc stream and are not doubled.
            self.num_regions = sum(
                1 if self._is_region_replicated(i) else 2
                for i in range(len(self._region_is_mla))
            )

        # Total local FA descriptors (boundary between FA and mamba descs).
        self.num_descs = self.num_regions * self.num_blocks

        with self._nixl_lock:
            descs = self.nixl_wrapper.get_reg_descs(caches_data, self.nixl_memory_type)
            logger.debug("Registering descs: %s", caches_data)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        logger.debug("Done registering descs")
        self._registered_descs.append(descs)

        self.device_kv_caches = kv_caches
        self.dst_num_blocks[self.engine_id] = self.num_blocks

        if self._has_mamba:
            logger.info(
                "Hybrid SSM registration: num_blocks=%s, "
                "logical_num_blocks=%s, ratio=%s, num_regions=%s, "
                "num_descs=%s, mamba_ssm_size=%s, block_len_per_layer=%s",
                self.num_blocks,
                self._logical_num_blocks,
                self._physical_blocks_per_logical_kv_block,
                self.num_regions,
                self.num_descs,
                self._mamba_ssm_size,
                set(self.block_len_per_layer),
            )

        # Register local/src descr for NIXL xfer.
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )

        # After KV Caches registered, listen for new connections.
        with self._nixl_lock:
            raw_agent_meta = self.nixl_wrapper.get_agent_metadata()
        agent_metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=raw_agent_meta,
            device_id=self.device_id,
            kv_caches_base_addr=self.kv_caches_base_addr[self.engine_id][self.tp_rank],
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            kv_cache_layout=self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=(
                self._physical_blocks_per_logical_kv_block
            ),
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            pp_layer_split=self.pp_layer_split,
        )
        # Wrap metadata in payload with hash for defensive decoding
        assert self.compat_hash is not None
        encoder = msgspec.msgpack.Encoder()
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encoder.encode(agent_metadata),
        )

    def _build_mamba_local(
        self,
        base_addresses: list[int],
        block_size_ratio: int,
    ) -> list[tuple[int, int, int]]:
        """Build desc regions (conv sub-projections + ssm) per layer for
        local mamba blocks with DS conv layout."""
        assert block_size_ratio == 1, (
            "Mamba 3-read transfer with block_size_ratio != 1 is not tested. "
            f"Got block_size_ratio={block_size_ratio}."
        )
        assert self._conv_decomp is not None
        conv_offsets = self._conv_decomp.local_conv_offsets
        conv_size, ssm_size = self._mamba_ssm_size
        num_blocks = self._logical_num_blocks * block_size_ratio
        physical_per_logical = self._physical_blocks_per_logical_kv_block

        result: list[tuple[int, int, int]] = []
        for i, base_addr in enumerate(base_addresses):
            # Jump one page_size, but ssm page_size may be bigger when kernel
            # locks block size to a specific value (physical_per_logical scale).
            page_stride = (
                self.block_len_per_layer[i] // block_size_ratio * physical_per_logical
            )
            for off, sz in conv_offsets:
                for blk in range(num_blocks):
                    result.append(
                        (base_addr + blk * page_stride + off, sz, self.device_id)
                    )
            # SSM temporal state follows the conv state.
            for blk in range(num_blocks):
                result.append(
                    (
                        base_addr + blk * page_stride + conv_size,
                        ssm_size,
                        self.device_id,
                    )
                )
        return result

    def _build_mamba_remote(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        tp_ratio: int,
        transfer_info: EngineTransferInfo,
    ) -> list[tuple[int, int, int]]:
        """Build remote desc regions (conv sub-projections + ssm) per layer.
        For hetero-TP, each D rank reads only its sub-projection slice from
        the P rank."""
        assert self._conv_decomp is not None
        effective_ratio = max(tp_ratio, 1)
        # Mamba conv state is always TP-sharded, even when attention KV
        # is replicated (num_kv_heads < tp_size).
        local_offset = self.tp_rank % effective_ratio
        conv_size_remote = nixl_agent_meta.ssm_sizes[0]

        conv_offsets = self._conv_decomp.remote_conv_offsets(local_offset, tp_ratio)
        if tp_ratio >= 1:
            ssm_read_size = self._mamba_ssm_size[1]
        else:
            ssm_read_size = nixl_agent_meta.ssm_sizes[1]

        remote_physical_per_logical = transfer_info.remote_physical_blocks_per_logical
        num_blocks = nixl_agent_meta.num_blocks // remote_physical_per_logical
        device_id = nixl_agent_meta.device_id

        result: list[tuple[int, int, int]] = []
        # NOTE (ZhanqiuHu): use per-layer block_lens[i], not [0], in case
        # block lengths vary across layers (e.g. MLA).
        for i, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
            page_stride = nixl_agent_meta.block_lens[i] * remote_physical_per_logical
            for off, sz in conv_offsets:
                for blk in range(num_blocks):
                    result.append((base_addr + blk * page_stride + off, sz, device_id))
            # SSM temporal state is also TP-sharded on the heads dimension.
            for blk in range(num_blocks):
                ssm_addr = (
                    base_addr
                    + blk * page_stride
                    + conv_size_remote
                    + local_offset * ssm_read_size
                )
                result.append((ssm_addr, ssm_read_size, device_id))
        return result

    def _build_fa_local(
        self,
        base_addresses: list[int],
        block_size_ratio: int,
    ) -> list[tuple[int, int, int]]:
        """Build local FA descriptors for all layers."""
        assert self.transfer_topo is not None
        num_blocks = self.num_blocks * block_size_ratio
        result: list[tuple[int, int, int]] = []
        for i, base_addr in enumerate(base_addresses):
            kv_block_len = (
                self.get_backend_aware_kv_block_len(
                    layer_idx=i, first_split=True, mamba_view=False
                )
                // block_size_ratio
            )
            page_stride = self.block_len_per_layer[i] // block_size_ratio
            for block_id in range(num_blocks):
                block_offset = block_id * page_stride
                addr = base_addr + block_offset
                result.append((addr, kv_block_len, self.device_id))

            if (
                self.transfer_topo.virtually_split_kv_in_blocks
                and not self._is_region_replicated(i)
            ):
                # Separate and interleave K/V regions to maintain the same
                # descs ordering. This is needed for selecting contiguous heads
                # when split across TP ranks. (Skipped for key-only REPLICATE.)
                second_split = self.get_backend_aware_kv_block_len(
                    layer_idx=i, first_split=False, mamba_view=False
                )
                for block_id in range(num_blocks):
                    block_offset = block_id * page_stride
                    addr = base_addr + block_offset
                    v_addr = addr + kv_block_len
                    result.append((v_addr, second_split, self.device_id))
        return result

    def _build_fa_remote(
        self,
        plan: TPMapping,
        nixl_agent_meta: NixlAgentMetadata,
        block_size_ratio: int,
    ) -> list[tuple[int, int, int]]:
        """Build remote FA descriptors for all layers."""
        assert self.transfer_topo is not None
        fa_group_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        # SPLIT regions read their head slice from this many remote ranks at a
        # per-rank offset; REPLICATE regions read the whole block once.
        split_reads = len(plan.source_ranks_per_group[fa_group_idx])
        num_blocks = nixl_agent_meta.num_blocks
        result: list[tuple[int, int, int]] = []
        for i, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
            replicated = self._is_region_replicated(i)
            # Read our whole local region size from remote..
            local_block_len = self.get_backend_aware_kv_block_len(
                layer_idx=i, first_split=True, mamba_view=False
            )
            remote_kv_block_len = local_block_len // block_size_ratio
            if block_size_ratio > 1:
                # ..using remote kv_block_len as transfer unit
                local_block_len = remote_kv_block_len

            # REPLICATE reads the whole block once at offset 0; SPLIT gathers
            # its head slice from `split_reads` remote ranks at a per-rank offset.
            num_reads = 1 if replicated else split_reads
            rank_offset = (
                0 if replicated else plan.rank_offset_factor * remote_kv_block_len
            )
            local_block_len = local_block_len // num_reads

            page_size = nixl_agent_meta.block_lens[i]
            for block_id in range(num_blocks):
                block_offset = block_id * page_size
                # For each block, grab the kv heads chunk belonging to current local
                # tp rank of size local_block_len.
                addr = base_addr + block_offset + rank_offset
                result.append((addr, local_block_len, nixl_agent_meta.device_id))

            emits_v = self.transfer_topo.virtually_split_kv_in_blocks and not replicated
            if emits_v:
                # With FlashInfer index V separately to allow head splitting.
                second_split = self.get_backend_aware_kv_block_len(
                    layer_idx=i, first_split=False, mamba_view=False
                )
                second_split = second_split // num_reads
                for block_id in range(num_blocks):
                    block_offset = block_id * page_size
                    addr = base_addr + block_offset + rank_offset
                    # Hop over the first split of remote page, K, to read V.
                    v_addr = addr + nixl_agent_meta.block_lens[i] // 2
                    result.append((v_addr, second_split, nixl_agent_meta.device_id))
        return result

    def register_local_xfer_handler(
        self,
        block_size: int,
    ) -> tuple[int, list[tuple[int, int, int]]]:
        """
        Function used for register local xfer handler with local block_size or
        Remote block_size.

        When local block_size is same as remote block_size, we use local block_size
        to register local_xfer_handler during init.

        When remote block size is less than local block size, we need to use
        register another local_xfer_handler using remote block len to ensure
        data copy correctness.
        """
        assert self.transfer_topo is not None
        block_size_ratio = self.block_size // block_size
        local_base_addresses = self.kv_caches_base_addr[self.engine_id][self.tp_rank]

        blocks_data = self._build_fa_local(local_base_addresses, block_size_ratio)
        logger.debug(
            "Created %s blocks for src engine %s and rank %s on device id %s",
            len(blocks_data),
            self.engine_id,
            self.tp_rank,
            self.device_id,
        )
        if self._has_mamba:
            assert self.num_descs == len(blocks_data)
            # TODO (ZhanqiuHu): For homogeneous TP (tp_ratio == 1), the 3-descs split
            # is unnecessary — a single conv desc per block suffices.  Consider
            # adding a fast path that falls back to the standard 2-region
            # registration (_build_fa_local mamba=True) when no hetero-TP
            # remote has been seen.  Currently we always register 4 regions
            # because local descs are created before knowing the remote TP.
            logger.debug("Registering local Mamba descriptors (4 regions/layer)")
            blocks_data.extend(
                self._build_mamba_local(local_base_addresses, block_size_ratio)
            )

        with self._nixl_lock:
            descs = self.nixl_wrapper.get_xfer_descs(blocks_data, self.nixl_memory_type)
            # NIXL_INIT_AGENT to be used for preparations of local descs.
            dlist_handle = self.nixl_wrapper.prep_xfer_dlist("NIXL_INIT_AGENT", descs)
        return dlist_handle, blocks_data

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
    ) -> str:
        """
        Add the remote NIXL agent and prepare the descriptors for reading cache
        blocks from remote.

        In particular, handle both homogeneous and heterogeneous TP. The former
        requires local rank_i to read from remote rank_i.
        The latter, in the case of D.world_size < P.world_size, requires that a
        local (D) TP worker reads from multiple remote (P) TP workers.
        Conversely, assuming D.world_size > P.world_size, two or more local TP
        workers will read from a single remote TP worker.

        Here's an example for the last case described above (non-MLA):

        rank_offset     p_remote_tp_rank
        (kv split no)
        --------------------------------
            0                 0      Worker0  ---- 1st half of KV ----> Worker0  [ KV Cache ]
                                                                        /
            1                 0      Worker1  ---- 2nd half of KV -----/

            0                 1      Worker2  ---- 1st half of KV ----> Worker1  [ KV Cache ]
                                                                        /
            1                 1      Worker3  ---- 2nd half of KV -----/


                                Decoder TP workers                     Prefix TP workers
                                  (world_size=4)                         (world_size=2)
                                                 tp_ratio = 4 // 2 = 2

        Considering the KV Caches, if P-Worker_i has cache size [2, num_blocksP, kv_heads, block_size, head_dim]
        then D-Worker_j has [2, num_blocksD, kv_heads//tp_ratio, block_size, head_dim]. Mind the "HND" layout format.
        Assuming num_blocksD >= num_blocksP, D-Worker0 reads from P-Worker0 by preparing the kv_heads//tp_ratio
        first heads from all the slots of all the blocks. D-Worker1 will do the same, but reading the second split
        along the kv_heads dimension, and so forth until "tp_ratio" D TP workers have pulled from P-Worker0.

        Note that the above will also hold true for the homogeneous TP case, where tp_ratio evaluates to 1.

        Regarding MLA case, the cache is replicated across TP workers so the rank_offset will just always be 0
        so that the whole cache is shared by "tp_ratio" D TP workers.

        For Mamba hetero-TP, both tp_ratio > 0 (D_TP > P_TP) and
        tp_ratio < 0 (P_TP > D_TP) are supported by the 3-read transfer.
        """  # noqa: E501
        engine_id = nixl_agent_meta.engine_id
        # TODO re-evaluate refreshing for scaling/recovery
        if remote_tp_rank in self._remote_agents.get(engine_id, {}):
            logger.debug(
                "Remote agent with engine_id %s and rank"
                "%s already exchanged metadata, skip handshake.",
                engine_id,
                remote_tp_rank,
            )
            return self._remote_agents[engine_id][remote_tp_rank]

        ### Register remote engine in TransferTopology (idempotent).
        assert self.transfer_topo is not None
        transfer_topo = self.transfer_topo
        physical_blocks_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        transfer_info = EngineTransferInfo(
            remote_tp_size=remote_tp_size,
            remote_block_size=nixl_agent_meta.block_size,
            remote_block_len=nixl_agent_meta.block_lens[0],
            remote_physical_blocks_per_logical=physical_blocks_per_logical,
            remote_pp_rank=nixl_agent_meta.pp_rank,
        )
        transfer_topo.register_remote_engine(engine_id, transfer_info)
        logger.info("Transfer plan: %s", transfer_topo.describe(engine_id))

        self.tp_mappings[engine_id] = compute_tp_mapping(
            transfer_topology=transfer_topo,
            remote_tp_size=remote_tp_size,
            group_spec_types=self._group_spec_types,
        )

        with self._nixl_lock:
            remote_agent_name = self.nixl_wrapper.add_remote_agent(
                nixl_agent_meta.agent_metadata
            )

        # Create dst descs and xfer side handles. TP workers have same #blocks
        # so we only register once per engine_id.
        # Example:
        # block_size_ratio > 1:
        # remote:               | 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|
        # local origin:|          0|          1|          8|         12|
        # local mapped:| 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|
        block_size_ratio = transfer_topo.block_size_ratio(nixl_agent_meta.block_size)

        if engine_id not in self.dst_num_blocks:
            self.dst_num_blocks[engine_id] = nixl_agent_meta.num_blocks

        # Keep track of remote agent kv caches base addresses.
        self.kv_caches_base_addr[engine_id][remote_tp_rank] = (
            nixl_agent_meta.kv_caches_base_addr
        )
        self._validate_remote_agent_handshake(nixl_agent_meta, remote_tp_size)
        if getattr(self, "_archive", None) is not None:
            peers = self._archive_peer_versions.setdefault(engine_id, {})
            peers[remote_tp_rank] = nixl_agent_meta.archive_protocol_version
            restore = self._archive_peer_restore.setdefault(engine_id, {})
            restore[remote_tp_rank] = nixl_agent_meta.apc_restore

        # This is 1 when P and D `--tensor-parallel-size` match. Otherwise,
        # this is the ratio between the two sizes.
        tp_ratio = transfer_topo.tp_ratio(remote_tp_size)

        logger.debug(
            "Registering remote agent (%s, rank %s) memory regions with tp_ratio %s",
            engine_id,
            remote_tp_rank,
            tp_ratio,
        )

        plan = self.tp_mappings[engine_id]

        ### (Optional) Register local agent memory regions. MLA is not split.
        if (
            tp_ratio < 0
            and not self.use_mla
            and tp_ratio not in self.src_xfer_handles_by_tp_ratio
        ):
            # Remote tp_size > local tp_size: read from multiple remote ranks.
            # Logically "split" own regions into |tp_ratio| chunks. Mind that
            # we only do this once per remote tp_size (replica-friendly).
            self.src_xfer_handles_by_tp_ratio[tp_ratio] = []

            for handle_data in self._build_local_splits_from_plan(
                plan,
                self.src_blocks_data,
                self.num_descs,
            ):
                with self._nixl_lock:
                    descs = self.nixl_wrapper.get_xfer_descs(
                        handle_data, self.nixl_memory_type
                    )
                    handle = self.nixl_wrapper.prep_xfer_dlist("NIXL_INIT_AGENT", descs)
                self.src_xfer_handles_by_tp_ratio[tp_ratio].append(handle)

        ### Register remote agent memory regions
        # With homogeneous TP, D pulls the whole kv cache from corresponding rank. With
        # heterogeneous TP, prepare the descriptors by splitting the P KV cache along
        # kv_head dim, of D worker's kv_head size (D>P).
        # Eg. PTP1 DTP2 => P0 KV:[block0-KV_0 | block0-KV_1..].

        # Register all remote blocks, but only the corresponding kv heads.
        blocks_data = self._build_fa_remote(
            plan,
            nixl_agent_meta,
            block_size_ratio,
        )
        logger.debug(
            "Created %s blocks for dst engine %s with remote rank %s and local rank %s",
            len(blocks_data),
            engine_id,
            remote_tp_rank,
            self.tp_rank,
        )
        if self._has_mamba:
            logger.debug(
                "Registering remote Mamba blocks for engine %s rank %s",
                engine_id,
                remote_tp_rank,
            )
            blocks_data.extend(
                self._build_mamba_remote(
                    nixl_agent_meta,
                    tp_ratio,
                    transfer_info,
                )
            )

        # Register with NIXL. The whole-frame descriptors address the remote
        # by its own block stride but size each one by *our* frame length, so
        # an asymmetric packed layout would run them past the end of the
        # remote region and NIXL would reject the whole list. Such a pair only
        # ever transfers through the per-layer descriptors below, so skip a
        # list that could not be used anyway (pull_worker fails closed if a
        # request ever needs it).
        skip_whole_frame_dlist = (
            bool(self.local_packed_layer_regions)
            and bool(nixl_agent_meta.packed_layer_regions)
            and not self._packed_stride_matches.get(engine_id, True)
        )
        if skip_whole_frame_dlist:
            logger.info(
                "Unified KV: skipping whole-frame remote descriptors for engine "
                "%s rank %s; packed strides differ (local=%s, remote=%s).",
                engine_id,
                remote_tp_rank,
                self.block_len_per_layer[0] if self.block_len_per_layer else None,
                nixl_agent_meta.block_lens[0] if nixl_agent_meta.block_lens else None,
            )
        else:
            with self._nixl_lock:
                descs = self.nixl_wrapper.get_xfer_descs(
                    blocks_data, self.nixl_memory_type
                )
                self.dst_xfer_side_handles[engine_id][remote_tp_rank] = (
                    self.nixl_wrapper.prep_xfer_dlist(remote_agent_name, descs)
                )
        if nixl_agent_meta.packed_layer_regions:
            if len(nixl_agent_meta.kv_caches_base_addr) != 1:
                raise RuntimeError(
                    "Unified KV NIXL packed layer descriptors require exactly "
                    "one packed remote memory region."
                )
            remote_layer_blocks = self._build_packed_layer_blocks(
                nixl_agent_meta.kv_caches_base_addr[0],
                nixl_agent_meta.device_id,
                nixl_agent_meta.packed_layer_regions,
            )
            with self._nixl_lock:
                remote_layer_descs = self.nixl_wrapper.get_xfer_descs(
                    remote_layer_blocks, self.nixl_memory_type
                )
                self.remote_packed_layer_xfer_handles[engine_id][remote_tp_rank] = (
                    self.nixl_wrapper.prep_xfer_dlist(
                        remote_agent_name, remote_layer_descs
                    )
                )
            self.remote_packed_layer_regions[engine_id][remote_tp_rank] = {
                region.layer_name: region
                for region in nixl_agent_meta.packed_layer_regions
            }

        if block_size_ratio > 1:
            # when prefill with smaller block_size, we need to init a
            # new handler with same block_len to match
            with self._nixl_lock:
                self.src_xfer_handles_by_block_size[nixl_agent_meta.block_size] = (
                    self.register_local_xfer_handler(nixl_agent_meta.block_size)[0]
                )

        return remote_agent_name

    def _validate_packed_layer_regions(
        self, remote_regions: tuple[NixlPackedLayerRegion, ...]
    ) -> None:
        remote_by_layer = {region.layer_name: region for region in remote_regions}
        if len(remote_by_layer) != len(remote_regions):
            raise RuntimeError("Unified KV NIXL remote layer regions are not unique.")
        if set(remote_by_layer) != set(self.local_packed_layer_regions):
            raise RuntimeError(
                "Unified KV NIXL packed layer set mismatch: "
                f"local={sorted(self.local_packed_layer_regions)}, "
                f"remote={sorted(remote_by_layer)}."
            )
        ordinals = {region.region_ordinal for region in remote_regions}
        if ordinals != set(range(len(remote_regions))):
            raise RuntimeError(
                "Unified KV NIXL remote layer region ordinals must be contiguous."
            )
        for layer_name, remote in remote_by_layer.items():
            local = self.local_packed_layer_regions[layer_name]
            # ``frame_stride_bytes`` and ``layer_offset_bytes`` are deliberately
            # not compared: each side builds its own descriptor list from its
            # own geometry (see ``_build_packed_layer_blocks``, which is called
            # with the remote's regions for the remote handle), so a transfer
            # only needs the two sides to agree on how much data a page holds
            # and on the ordinal that names it. The consumer's universal block
            # layout gives partial CSA layers a different stride and offset
            # than the producer's, which is safe for exactly that reason.
            comparable = (
                "namespace_id",
                "region_ordinal",
                "payload_bytes",
                "slot_bytes",
            )
            for field_name in comparable:
                if getattr(local, field_name) != getattr(remote, field_name):
                    raise RuntimeError(
                        f"Unified KV NIXL geometry mismatch for {layer_name!r} "
                        f"field {field_name}: local={getattr(local, field_name)}, "
                        f"remote={getattr(remote, field_name)}."
                    )

    def _validate_remote_pipeline_stage(self, nixl_agent_meta: NixlAgentMetadata):
        """Refuse a peer worker that does not hold this worker's layers.

        A block id spans every stage, and each stage moves only its own
        layers between its P and D workers, so the peer must sit on the same
        stage of an engine that splits the layers the same way.

        Raises:
            RuntimeError: If the peer's pipeline stage, size or layer split
                differs from this worker's.
        """
        local = (self.pp_rank, self.pp_size, self.pp_layer_split)
        remote = (
            nixl_agent_meta.pp_rank,
            nixl_agent_meta.pp_size,
            nixl_agent_meta.pp_layer_split,
        )
        if remote != local:
            raise RuntimeError(
                "NIXL peer pipeline layout mismatch: local (pp_rank, pp_size, "
                f"layer_split)={local}, remote {nixl_agent_meta.engine_id} "
                f"{remote}. P and D must use the same pipeline parallel size "
                "and layer split, and pair stage by stage."
            )

    def _validate_remote_agent_handshake(
        self, nixl_agent_meta: NixlAgentMetadata, remote_tp_size: int
    ):
        """
        Validate the remote agent handshake metadata ensuring the
        invariants hold true.
        """
        remote_engine_id = nixl_agent_meta.engine_id
        if self.local_packed_layer_regions or nixl_agent_meta.packed_layer_regions:
            self._validate_packed_layer_regions(nixl_agent_meta.packed_layer_regions)

        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(remote_engine_id)
        assert remote_info.remote_tp_size == remote_tp_size

        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )
        # num_kv_heads > tp_size with P_TP > D_TP not supported for non-mamba.
        # Mamba models can have replicated FA KV with tp_ratio < 0.
        # MLA models do not need to handle kv replication.
        if not self.use_mla and not self._has_mamba:
            assert not (
                tp_ratio < 0 and self.transfer_topo.is_kv_replicated(remote_engine_id)
            )

        remote_physical_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        if (
            self._has_mamba
            and remote_physical_per_logical
            != self._physical_blocks_per_logical_kv_block
            and self.vllm_config.cache_config.enable_prefix_caching
        ):
            raise RuntimeError(
                "Prefix caching with heterogeneous physical_blocks_per_logical "
                "is not supported for Mamba hybrid models. "
                f"Local: {self._physical_blocks_per_logical_kv_block}, "
                f"Remote: {remote_physical_per_logical}. "
                "Disable prefix caching with --no-enable-prefix-caching."
            )

        if self._is_hma_required:
            assert block_size_ratio == 1, (
                "HMA does not support different remote block size yet"
            )
        kv_cache_layout = (
            self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout
        )
        if not self.use_mla and nixl_agent_meta.kv_cache_layout != kv_cache_layout:
            if (
                self.kv_transfer_config.enable_permute_local_kv
                and nixl_agent_meta.kv_cache_layout == "HND"
            ):
                logger.info(
                    "Remote is HND and local is NHD, enabled additional permute "
                    "on local device KV."
                )
                assert not self._is_hma_required, (
                    "HMA does not support block size post processing"
                )
                self.enable_permute_local_kv = True
            else:
                raise RuntimeError(
                    "Heterogeneous TP expects same kv_cache_layout. "
                    "Or enable experimental feature to use HND to NHD support by "
                    "setting 'enable_permute_local_kv'=True in --kv-transfer-config."
                )
        # if remote_agent used attn is not same as local,
        # hint heterogenuous attn post process
        if (
            nixl_agent_meta.attn_backend_name != self.backend_name
            and self.backend_name in ["CPU_ATTN"]
        ):
            if self._is_hma_required:
                raise RuntimeError(
                    "heterogeneous attn post process is not supported with HMA"
                )
            logger.info(
                "[Experimental] CPU_ATTN backend is used, "
                "hint heterogeneous attn post process"
            )
            self.enable_heterogeneous_attn_post_process = True

        # Heterogeneous TP requires head-splitting, which only works with
        # HND layout. MLA and replicated-KV cases don't split on heads.
        # Mamba doesn't support heterogeneous TP.
        if (
            abs(tp_ratio) != 1
            and not self.use_mla
            and not self.transfer_topo.is_kv_replicated(remote_engine_id)
            and kv_cache_layout != "HND"
            and not self.enable_permute_local_kv
        ):
            raise RuntimeError(
                "Heterogeneous TP head-dimension splitting requires contiguous heads. "
                "Use HND layout on the prefill side."
            )

        # Per-region block_len validation enforcing the P/D invariant.
        # REPLICATE regions (MLA, or a whole-model MLA / replicated-KV transfer)
        # only allow the number of blocks to differ; SPLIT regions scale with
        # the per-rank KV head ratio rather than the raw tp_ratio, because GQA
        # replication caps per-rank heads at 1 when tp > total_kv_heads
        # (issue #45330). Mamba uses the ssm_sizes counterpart, so skip here.
        # A packed allocation described by per-layer regions transfers through
        # those regions, never through the whole-block descriptors, so the two
        # sides may pack a block differently. Record whether they happen to
        # agree; the generic block-granular path is what actually needs them
        # to, and it checks this before issuing a transfer.
        self._packed_stride_matches[remote_engine_id] = bool(
            self.block_len_per_layer
            and nixl_agent_meta.block_lens
            and self.block_len_per_layer[0] == nixl_agent_meta.block_lens[0]
        )
        skip_block_len_check = bool(self.local_packed_layer_regions)

        if not self._has_mamba and not skip_block_len_check:
            assert len(self.block_len_per_layer) == len(nixl_agent_meta.block_lens), (
                "Number of KV layers must match between prefill and decode"
            )
            model_replicated = self.use_mla or self.transfer_topo.is_kv_replicated(
                remote_engine_id
            )
            total_kv_heads = self.transfer_topo.total_num_kv_heads
            local_heads = self.transfer_topo.local_physical_heads
            remote_heads = max(1, total_kv_heads // remote_tp_size)
            for i, local_len in enumerate(self.block_len_per_layer):
                replicated = model_replicated or self._is_region_replicated(i)
                remote_len = nixl_agent_meta.block_lens[i]
                if replicated:
                    assert local_len // block_size_ratio == remote_len, (
                        "KV cache sizes must match between P and D when "
                        f"replicated (region {i}: local={local_len}, "
                        f"remote={remote_len}, bsr={block_size_ratio})."
                    )
                elif tp_ratio > 0:
                    assert (
                        remote_len
                        == (local_len * remote_heads // local_heads) // block_size_ratio
                    ), (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads} "
                        f"// block_size_ratio {block_size_ratio}."
                    )
                else:
                    assert block_size_ratio == 1, (
                        "Different local/remote block sizes are not supported "
                        "when P TP > D TP."
                    )
                    assert remote_len == local_len * remote_heads // local_heads, (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads}."
                    )

        # TP workers that handhshake with same remote have same #blocks.
        assert self.dst_num_blocks[remote_engine_id] == nixl_agent_meta.num_blocks
        # Same number of regions/~layers.
        assert len(nixl_agent_meta.kv_caches_base_addr) == len(self.block_len_per_layer)

    def sync_recved_kv_to_device(self, req_id: str, meta: ReqMeta):
        """copy recved kv from host buffer to device."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        local_block_ids = meta.local_physical_block_ids
        # TODO (NickLucche) D2H<>H2D ops could benefit from coalescing io across groups
        for group_block_ids in local_block_ids:
            self.copy_blocks(
                self.host_xfer_buffers,
                self.device_kv_caches,
                group_block_ids,
                group_block_ids,
                "h2d",
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "synced recved kv of request[%s] to device kv buffer,"
                "local_block_ids: %s. ",
                req_id,
                ",".join(map(str, local_block_ids)),
            )

    def save_kv_to_host(self, metadata: NixlConnectorMetadata):
        """copy kv from device to host buffer."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        for req_id, meta in metadata.reqs_to_save.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "save_load_kv for request[%s] to host xfer buffer."
                    "local_block_ids: %s. ",
                    req_id,
                    ",".join(map(str, meta.local_physical_block_ids)),
                )
            # blocking
            for group_block_ids in meta.local_physical_block_ids:
                self.copy_blocks(
                    self.device_kv_caches,
                    self.host_xfer_buffers,
                    group_block_ids,
                    group_block_ids,
                    "d2h",
                )

    def post_process_device_kv_on_receive(
        self,
        block_size_ratio: int,
        block_ids_list: list[list[int]],
    ):
        """
        Post process device kv cache after receiving from remote.

        3 types of post processing supported:
            * kv_cache_postprocess_layout => convert from HND to NHD
            * kv_cache_postprocess_blksize => convert from small block size
              to large block size
            * kv_cache_postprocess_blksize_and_layout => convert from small
              block size to large block size and convert from HND to NHD

        """
        if len(self.device_kv_caches) == 0:
            return
        assert block_size_ratio >= 1, "Only nP < nD supported currently."
        assert self.transfer_topo is not None
        if self.enable_permute_local_kv and block_size_ratio > 1:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger and permuting layout from HND"
                " to NHD.",
                block_size_ratio,
            )
        elif self.enable_permute_local_kv:
            logger.debug(
                "Post-processing device kv cache on receive by permuting layout"
                "from HND to NHD."
            )
        else:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger.",
                block_size_ratio,
            )

        split_k_and_v = self.transfer_topo.split_k_and_v

        for block_ids in block_ids_list:
            indices = torch.tensor(block_ids, device=self.device_type, dtype=torch.long)

            for _, cache_or_caches in self.device_kv_caches.items():
                cache_list = cache_or_caches if split_k_and_v else [cache_or_caches]
                for cache in cache_list:
                    if self.enable_permute_local_kv and block_size_ratio > 1:
                        kv_postprocess_blksize_and_layout_on_receive(
                            cache, indices, block_size_ratio
                        )
                    elif self.enable_permute_local_kv:
                        kv_postprocess_layout_on_receive(cache, indices)
                    else:
                        kv_postprocess_blksize_on_receive(
                            cache, indices, block_size_ratio
                        )

    def post_process_device_kv_on_receive_heterogeneous_attn(
        self, block_ids: list[int]
    ):
        """
        Post process device kv cache after receiving from remote
        for heterogeneous attention.
        """
        assert self.enable_heterogeneous_attn_post_process

        indices = torch.tensor(block_ids, device=self.device_type, dtype=torch.long)

        for _, cache_or_caches in self.device_kv_caches.items():
            blocks_to_update = cache_or_caches.index_select(1, indices)
            current_platform.pack_kv_cache(
                key=blocks_to_update[0],
                value=blocks_to_update[1],
                key_cache=cache_or_caches[0],
                value_cache=cache_or_caches[1],
                block_ids=block_ids,
                indices=indices,
            )

    def get_finished(
        self, finished_req_ids: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        """
        Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        self.release_unified_kv_staging(finished_req_ids or set())
        assert self.transfer_topo is not None
        done_sending = self._get_new_notifs()
        done_recving = self._pop_done_transfers(self._recving_transfers)

        # Drain queue of requests where handshake or transfer setup failed.
        failed_recv_reqs = set[ReqId]()
        while not self._failed_recv_reqs.empty():
            try:
                failed_recv_reqs.add(self._failed_recv_reqs.get_nowait())
            except queue.Empty:
                break

        # Add failed requests to done_recving for scheduler tracking
        # (blocks are already marked invalid, scheduler will handle recompute)
        done_recving.update(failed_recv_reqs)

        if len(done_sending) > 0 or len(done_recving) > 0:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving (%s failed)",
                self.tp_rank,
                len(done_sending),
                len(done_recving),
                len(failed_recv_reqs),
            )

        block_ids_for_blocksize_post_process = defaultdict(list)
        block_ids_for_heterogeneous_attn_post_process = list[list[int]]()
        for req_id in done_recving:
            # clean up metadata for completed requests
            meta = self._recving_metadata.pop(req_id, None)
            assert meta is not None, f"{req_id} not found in recving_metadata list"

            # Skip KV sync and post-processing for failed requests
            if req_id in failed_recv_reqs:
                logger.warning(
                    "Skipping KV post-processing for failed request %s",
                    req_id,
                )
                continue

            assert meta.remote is not None
            if self.use_host_buffer:
                self.sync_recved_kv_to_device(req_id, meta)

            # post processing for heteroblocksize
            remote_info = self.transfer_topo.get_engine_info(meta.remote.engine_id)
            block_size_ratio = self.transfer_topo.block_size_ratio(
                remote_info.remote_block_size
            )
            if not self.use_mla and (
                block_size_ratio > 1 or self.enable_permute_local_kv
            ):
                assert not self._is_hma_required
                block_ids_for_blocksize_post_process[block_size_ratio].append(
                    meta.local_physical_block_ids[0]
                )
            # post processing for heterogeneous attention
            if self.enable_heterogeneous_attn_post_process:
                block_ids_for_heterogeneous_attn_post_process.append(
                    meta.local_physical_block_ids[0]
                )
        for (
            block_size_ratio,
            block_ids_list,
        ) in block_ids_for_blocksize_post_process.items():
            self.post_process_device_kv_on_receive(block_size_ratio, block_ids_list)

        for block_ids in block_ids_for_heterogeneous_attn_post_process:
            self.post_process_device_kv_on_receive_heterogeneous_attn(block_ids)

        self._sync_device_after_mamba_recv(done_recving, failed_recv_reqs)

        # Handle timeout to avoid stranding blocks on remote.
        self._expire_leased_sends(time.perf_counter(), done_sending)

        done_recving = self._filter_finished_recving(
            done_recving, failed_recv_reqs, finished_req_ids or set()
        )
        return done_sending, done_recving

    def _filter_finished_recving(
        self,
        done_recving: set[str],
        failed_recv_reqs: set[str],
        finished_req_ids: set[str],
    ) -> set[str]:
        """Apply protocol admission after retiring and postprocessing READs."""
        return done_recving

    def _expire_leased_sends(self, now: float, done_sending: set) -> None:
        """Release never-retrieved sends whose lease expired.

        Unified-KV requests with a live peer-fetch binding are renewed
        instead of released: their blocks back on-demand fetches for the
        whole decode, and the consumer's terminal notification (the
        read-done notification) completes the transfer through the ordinary
        done-sending path. Renewals are bounded so a dropped terminal
        notification cannot strand blocks forever.
        """
        while self._reqs_to_send:
            req_id, expires = next(iter(self._reqs_to_send.items()))
            # Sorted dict, oldest requests are put first so we can exit early.
            if now < expires:
                break
            archive = getattr(self, "_archive", None)
            if archive is not None and archive.holds_request(req_id):
                # A lease cannot prove that asynchronous archive reads stopped.
                # Its bounded quarantine owns this source until explicit retirement.
                del self._reqs_to_send[req_id]
                self._reqs_to_send[req_id] = now + self._lease_extension
                continue
            if req_id in self._unified_kv_lease_exempt:
                renewals = self._unified_kv_lease_renewals.get(req_id, 0)
                if renewals < _MAX_UNIFIED_KV_LEASE_RENEWALS:
                    if renewals == 0:
                        logger.info(
                            "Unified KV request %s outlives its NIXL lease; "
                            "renewing while its peer-fetch binding is live.",
                            req_id,
                        )
                    self._unified_kv_lease_renewals[req_id] = renewals + 1
                    del self._reqs_to_send[req_id]
                    # Re-insert at the tail so the oldest-first walk continues.
                    self._reqs_to_send[req_id] = now + self._lease_extension
                    continue
                logger.warning(
                    "Unified KV request %s exceeded %d lease renewals; "
                    "releasing blocks — the consumer's terminal notification "
                    "never arrived.",
                    req_id,
                    _MAX_UNIFIED_KV_LEASE_RENEWALS,
                )
            count = self.consumer_notification_counts_by_req.pop(req_id, 0)
            self.xfer_stats.record_kv_expired_req()
            logger.warning(
                "Releasing expired KV blocks for request %s which were "
                "retrieved by %d remote worker(s) before lease expired.",
                req_id,
                count,
            )
            self._reqs_to_process.remove(req_id)
            del self._reqs_to_send[req_id]
            self._unified_kv_lease_renewals.pop(req_id, None)
            done_sending.add(req_id)

        if len(self._unified_kv_lease_renewals) > 1024:
            # Prune counters for requests that left the lease map normally.
            self._unified_kv_lease_renewals = {
                req_id: count
                for req_id, count in self._unified_kv_lease_renewals.items()
                if req_id in self._reqs_to_send
            }

    def _sync_device_after_mamba_recv(
        self,
        done_recving: set[str],
        failed_recv_reqs: set[str],
    ) -> None:
        """Synchronize ROCm direct-GPU Mamba receives before model execution."""
        if (
            not current_platform.is_rocm()
            or not self._has_mamba
            or self.use_host_buffer
            or not (done_recving - failed_recv_reqs)
        ):
            return

        torch.accelerator.synchronize()

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer notification.

        Subclasses must implement this to handle mode-specific notifications.
        """
        raise NotImplementedError

    def _refresh_unified_kv_lease_exempt(self, metadata: NixlConnectorMetadata) -> None:
        """Refresh the live peer-fetch binding set used by the lease expiry.

        The producer scheduler republishes the ids each step; an id that was
        retired (its transfer completed via the consumer's terminal
        # notification) drops out, letting any surviving lease expire
        normally.
        """
        self._unified_kv_lease_exempt = set(metadata.unified_kv_lease_exempt)

    def _handle_heartbeat(self, payload: str) -> None:
        """Extend leases for requests referenced in a heartbeat.

        Args:
            payload: comma-separated P-side request IDs, e.g.
                     "req_abc,req_def".
        """
        new_expiry = time.perf_counter() + self._lease_extension
        for req_id in payload.split(","):
            if req_id in self._reqs_to_send:
                old = self._reqs_to_send[req_id]
                self._reqs_to_send[req_id] = max(old, new_expiry)
                logger.debug(
                    "Heartbeat extended lease for request %s "
                    "by %ds (old_expiry=%.1f, new_expiry=%.1f)",
                    req_id,
                    self._lease_extension,
                    old,
                    new_expiry,
                )

    def _pop_done_transfers(self, transfers: dict[str, list[int]]) -> set[str]:
        """
        Pop completed xfers by checking for DONE state.
        Args:
            transfers: dict of req_id -> list[running_xfer]
        Returns:
            set of req_ids that have all done xfers
        """
        done_req_ids: set[str] = set()
        for req_id, handles in list(transfers.items()):
            in_progress = []
            for handle in handles:
                try:
                    with self._nixl_lock:
                        xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                        if xfer_state == "DONE":
                            # Get telemetry from NIXL
                            res = self.nixl_wrapper.get_xfer_telemetry(handle)
                            self.xfer_stats.record_transfer(res)
                            self.nixl_wrapper.release_xfer_handle(handle)
                            continue
                    if xfer_state == "PROC":
                        in_progress.append(handle)
                        continue
                    else:
                        self._log_failure(
                            failure_type="transfer_failed",
                            msg="Marking blocks as invalid",
                            req_id=req_id,
                            xfer_state=xfer_state,
                        )
                        self._handle_failed_transfer(req_id, handle)
                except Exception as e:
                    self._log_failure(
                        failure_type="transfer_exception",
                        msg="Marking blocks as invalid",
                        req_id=req_id,
                        error=e,
                    )
                    self._handle_failed_transfer(req_id, handle)

            if not in_progress:
                # Only report request as completed when all transfers are done.
                done_req_ids.add(req_id)
                del transfers[req_id]
            else:
                transfers[req_id] = in_progress
        return done_req_ids

    def _handle_failed_transfer(self, req_id: str, handle: int | None):
        """
        Handle a failed transfer by marking all (logical) blocks as invalid and
        recording the failure.

        Args:
            req_id: The request ID.
            handle: The transfer handle.
        """
        # Use .get() here as the metadata cleanup is handled by get_finished()
        # TODO (NickLucche) handle failed transfer for HMA.
        if (meta := self._recving_metadata.get(req_id)) and not self._is_hma_required:
            self._invalid_block_ids.put(set(meta.local_block_ids[0]))
        self._failed_recv_reqs.put(req_id)
        if handle is not None:
            with self._nixl_lock:
                self.nixl_wrapper.release_xfer_handle(handle)
        self.xfer_stats.record_failed_transfer()

    def _send_heartbeats(self, metadata: NixlConnectorMetadata) -> None:
        """
        Send heartbeat notifications to remote engines, extending lease on KV blocks.
        """
        for engine_id, hb_info in metadata.heartbeat_by_engine.items():
            # Proactive handshake (this request may still be in waiting queue) so
            # the **next** heartbeat for this remote can go through.
            if (
                self._ensure_handshake(
                    engine_id, hb_info.host, hb_info.port, hb_info.tp_size
                )
                is not None
            ):
                continue  # handshake is still pending

            # Build the heartbeat message: "HB:req1,req2,..."
            hb_msg = ("HB:" + ",".join(hb_info.req_ids)).encode()
            for agent_name in self._remote_agents[engine_id].values():
                try:
                    with self._nixl_lock:
                        self.nixl_wrapper.send_notif(agent_name, notif_msg=hb_msg)
                except Exception:
                    logger.debug(
                        "Failed to send heartbeat to engine %s",
                        engine_id,
                        exc_info=True,
                    )

    def get_mapped_blocks(
        self, block_ids: np.ndarray, block_size_ratio: int
    ) -> np.ndarray:
        """
          Calculates the new set of block IDs by mapping every element
          in the (potentially sparse) input array.
          Example: block_ids=[0, 2], block_size_ratio=2
        get_mapped_blocks    0     1     [2     3]     4     5
              # remote is |h0-b0|h1-b0||h0-b1|h1-b1||h0-b1|h1-b1||
              # local is  |h0-b0......||h1-b0......||h2-b0........
        local_block_ids         0           [1]           2
        """
        if block_ids.size == 0:
            return np.array([], dtype=np.int64)

        start_ids = block_ids * block_size_ratio
        offsets = np.arange(block_size_ratio)
        mapped_2d = start_ids[:, None] + offsets[None, :]

        return mapped_2d.flatten().astype(np.int64)

    def _logical_to_kernel_block_ids(self, block_ids: BlockIds) -> BlockIds:
        """
        Convert logical block ids to kernel physical block ids.
        This is required when the logical block size (the one set by the user)
        does not match the one required by the attn backend.
        """
        if self._physical_blocks_per_logical_kv_block == 1:
            # Noop when physical and logical block sizes are the same
            return block_ids
        block_arange = np.arange(0, self._physical_blocks_per_logical_kv_block).reshape(
            1, -1
        )
        # Mamba blocks have no logical<>physical discrepancy
        group_specs = self.kv_cache_config.kv_cache_groups
        return [
            BlockTable.map_to_kernel_blocks(
                np.array(group),
                self._physical_blocks_per_logical_kv_block,
                block_arange,
            ).tolist()
            if not isinstance(group_specs[i].kv_cache_spec, MambaSpec)
            else group
            for i, group in enumerate(block_ids)
        ]

    def _apply_prefix_caching(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        remote_physical_per_logical: int,
    ) -> tuple[BlockIds, list]:
        """Apply prefix caching by trimming local/remote block ID lists.

        For non-Mamba models: end-trim remote to match local count, so that
        already-cached prefix blocks are skipped in the transfer.

        For Mamba hybrid (prefix caching not yet supported): front-trim both
        to the minimum count to handle kernel block count discrepancies from
        logical block rounding in heterogeneous TP.
        """
        # Partial prefix cache hit: just read uncomputed blocks.
        # Skip mamba groups — their blocks represent full state (conv+ssm),
        # not per-token data, so trimming would corrupt the transfer.
        remote_block_ids = list(remote_block_ids)
        if not self._has_mamba:
            for i, remote_group in enumerate(remote_block_ids):
                num_local_blocks = len(local_block_ids[i])
                assert num_local_blocks <= len(remote_group)
                if num_local_blocks < len(remote_group):
                    remote_block_ids[i] = remote_group[-num_local_blocks:]
        else:
            # (NOTE: ZhanqiuHu) Mamba hybrid: no prefix caching support so far.HeteroTP
            # can cause different kernel block counts due to logical block rounding.
            # Example: 640 prompt tokens, kernel_block_size=64
            #   remote physical_per_logical=10, local physical_per_logical=6
            #   remote logical ids from kv_transfer_params = [0]
            #   local logical ids allocated = [0, 1]
            #   remote kernel blocks: [0..9]  (1*10=10)
            #   local kernel blocks:  [0..11] (2*6=12)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            # Vice versa (remote physical_per_logical=6, local=10):
            #   remote logical ids = [0, 1], local logical ids = [0]
            #   remote kernel blocks: [0..11] (2*6=12)
            #   local kernel blocks:  [0..9]  (1*10=10)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            local_block_ids = list(local_block_ids)
            for i, remote_group in enumerate(remote_block_ids):
                num_local_blocks = len(local_block_ids[i])
                num_remote_blocks = len(remote_group)
                if (
                    _is_ssm_spec(self._group_spec_types[i])
                    and num_local_blocks < num_remote_blocks
                ):
                    # NOTE (NickLucche): With prefix caching on SSM, (remote) blocks
                    # prior to the last one are placeholders (null blocks). Mind that
                    # this doesn't really impact transfer, as we only still care about
                    # the last "block", the full in-place state.
                    assert num_local_blocks == 1, "SSM can only have one local block"
                    remote_block_ids[i] = remote_group[-num_local_blocks:]
                elif (
                    self._physical_blocks_per_logical_kv_block
                    == remote_physical_per_logical
                    and num_local_blocks < num_remote_blocks
                ):
                    # Partial prefix cache hit for FA group.
                    remote_block_ids[i] = remote_group[-num_local_blocks:]
                else:
                    # TODO Handle prefix caching with different block_sizes
                    max_padding = max(
                        self._physical_blocks_per_logical_kv_block,
                        remote_physical_per_logical,
                    )
                    assert abs(num_local_blocks - num_remote_blocks) < max_padding, (
                        f"Group {i}: |{num_local_blocks} - "
                        f"{num_remote_blocks}| >= {max_padding}"
                    )
                    num_blocks = min(num_local_blocks, num_remote_blocks)
                    local_block_ids[i] = local_block_ids[i][:num_blocks]
                    remote_block_ids[i] = remote_group[:num_blocks]
        return local_block_ids, remote_block_ids

    def _logical_to_remote_kernel_block_ids(
        self, block_ids: BlockIds, remote_physical_per_logical: int
    ) -> BlockIds:
        """Map logical block IDs to physical kernel block IDs on the remote.

        Args:
            block_ids: per-group lists of logical block IDs.
            remote_physical_per_logical: remote engine's physical blocks
                per logical block.

        Returns:
            Same structure with FA groups expanded (each logical block L
            becomes kernel blocks [L*remote_physical_per_logical, ..
            L*remote_physical_per_logical +
            remote_physical_per_logical - 1]).
            Mamba groups are passed through unchanged.
        """
        if remote_physical_per_logical == 1:
            return block_ids
        remote_arange = np.arange(remote_physical_per_logical).reshape(1, -1)
        group_specs = self.kv_cache_config.kv_cache_groups
        result = [
            BlockTable.map_to_kernel_blocks(
                np.array(group),
                remote_physical_per_logical,
                remote_arange,
            ).tolist()
            if not isinstance(group_specs[i].kv_cache_spec, MambaSpec)
            else group
            for i, group in enumerate(block_ids)
        ]
        return result

    def get_backend_aware_kv_block_len(
        self, layer_idx: int, first_split: bool = True, mamba_view: bool = False
    ) -> int:
        """
        Get the block length for one K/V element (K and V have the same size).

        For FA and other backends, this is equal to the length of the whole
        block, as K and V are in separate regions.
        For FlashInfer, this is half the length of the whole block, as K and V
        share the same region.
        Similarly, for SSM-based models, state and conv are interleaved, but crucially
        the their size differs.
        Reference diagram:
                            KVCacheTensor (Shared)
                               /       \\
                              /         \\
                             /           \\
        Attention (FlashInfer) View      Mamba View
                  |                          |
                  |                          |
           +-------------------+         +-------------------+
           | KVCacheTensor     |         | KVCacheTensor      |
           |                   |         |                    |
           |<----- page ------>|         |<----- page ------->|
           |       size        |         |       size         |
           |  Key 0  |  Val 0  |         |Conv 0  |   SSM 0   |
           |  Key 1  |  Val 1  |         |Conv 1  |   SSM 1   |
           |   ...   |   ...   |         |  ...   |    ...    |
           | Key N-2 | Val N-2 |         |Conv N-2|   SSM N-2 |
           | Key N-1 | Val N-1 |         |Conv N-1|   SSM N-1 |
           +-------------------+         +--------------------+
           |1st_split-2nd_split|         |1st_split-2nd_split |
        """
        assert self.transfer_topo is not None
        virtually_split = self.transfer_topo.virtually_split_kv_in_blocks
        if virtually_split and mamba_view:
            block_len = self._mamba_ssm_size[not first_split]
        else:
            half_block = virtually_split and not self._is_region_replicated(layer_idx)
            block_len = self.block_len_per_layer[layer_idx] // (2 if half_block else 1)
        return block_len

    def bind_unified_kv_admission_commands(self, metadata) -> None:
        """Replace the current step's free-target admission command table."""
        from vllm.v1.unified_kv.admission import (
            UnifiedKVAdmissionCommandMetadata,
        )

        self._unified_kv_worker_step = getattr(self, "_unified_kv_worker_step", 0) + 1
        if metadata is None:
            getattr(self, "_unified_kv_admission_commands", {}).clear()
            return
        if not isinstance(metadata, UnifiedKVAdmissionCommandMetadata):
            raise TypeError("Unexpected Unified KV admission command metadata.")
        from vllm.v1.unified_kv.config import get_unified_kv_config

        replacement_enabled = get_unified_kv_config().replacement_enabled
        commands = {}
        for command in metadata.commands:
            if command.replacement_phase not in ("prepare", "commit", "rollback"):
                raise ValueError("unsupported Unified KV replacement command phase")
            if (
                command.victim_logical_page_id is not None
                and command.replacement_phase == "prepare"
                and not replacement_enabled
            ):
                raise ValueError("free targets only until replacement is enabled")
            existing = commands.get(command.identity)
            if existing is not None and existing != command:
                raise ValueError(
                    f"Conflicting admission command for {command.identity!r}."
                )
            commands[command.identity] = command
        self._unified_kv_admission_commands = commands
        active_generations = getattr(self, "_unified_kv_active_generations", None)
        if active_generations is None:
            active_generations = self._unified_kv_active_generations = {}
        for command in commands.values():
            active_generations[command.request_id] = max(
                active_generations.get(command.request_id, 0),
                command.request_generation,
            )

    def get_unified_kv_admission_command(self, identity):
        """Resolve against the command table for the current worker step."""
        return getattr(self, "_unified_kv_admission_commands", {}).get(identity)

    def get_unified_kv_admission_commands(self, identities):
        """Resolve several commands with one table lookup."""
        commands = getattr(self, "_unified_kv_admission_commands", {})
        return tuple(commands.get(identity) for identity in identities)

    def record_unified_kv_admission_result(self, result) -> None:
        """Collect one successful page admission for the next worker metadata."""
        from vllm.v1.unified_kv.admission import AdmissionResult

        if not isinstance(result, AdmissionResult):
            raise TypeError("Unified KV admission result has an unexpected type.")
        command = getattr(self, "_unified_kv_admission_commands", {}).get(
            result.identity
        )
        if command is None:
            self.record_unified_kv_admission_rejected()
            raise ValueError(
                "Unified KV admission result has no matching worker command."
            )
        if (
            result.target_block_id != command.target_block_id
            or result.staged_version != command.staged_version
            or result.fetch_epoch != command.staging_fetch_epoch
            or result.layer_name != command.layer_name
            or result.staged_score != command.staged_score
            or result.victim_logical_page_id != command.victim_logical_page_id
            or result.victim_version != command.victim_version
            or result.victim_fetch_epoch != command.victim_fetch_epoch
            or result.victim_score != command.victim_score
            or result.victim_request_id != command.victim_request_id
            or result.victim_request_generation != command.victim_request_generation
            or (
                command.victim_logical_page_id is not None
                and result.replacement_phase != "copied"
            )
        ):
            self.record_unified_kv_admission_rejected()
            raise ValueError("Unified KV admission result conflicts with its command.")
        completed = replace(
            result, worker_step=getattr(self, "_unified_kv_worker_step", 0)
        )
        results = getattr(self, "_unified_kv_admission_results", None)
        if results is None:
            results = self._unified_kv_admission_results = []
        for existing in results:
            if existing.identity == completed.identity:
                if existing != completed:
                    raise ValueError(
                        "Conflicting Unified KV admission results for "
                        f"identity={completed.identity!r}."
                    )
                stats = getattr(self, "xfer_stats", None)
                if stats is not None:
                    stats.record_admission_install_ack_dedup()
                return
        results.append(completed)
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_install_ack()

    @staticmethod
    def _make_unified_kv_staged_candidate(candidate):
        """Normalize a retained staging entry to admission wire metadata."""
        from vllm.v1.unified_kv.admission import AdmissionResult

        if isinstance(candidate, AdmissionResult):
            if candidate.action != "staging_only":
                raise ValueError("Staged candidates must use the staging_only action.")
            if candidate.copy_completed or candidate.target_block_id is not None:
                raise ValueError("Staged candidates cannot contain a target block.")
            if any(
                value is not None
                for value in (
                    candidate.victim_logical_page_id,
                    candidate.victim_version,
                    candidate.victim_fetch_epoch,
                    candidate.victim_score,
                )
            ):
                raise ValueError("Staged candidates support free targets only.")
            return candidate

        key = getattr(candidate, "key", candidate)
        values = {
            name: getattr(candidate, name, getattr(key, name, None))
            for name in (
                "request_id",
                "namespace_id",
                "layer_name",
                "logical_page_id",
                "fetch_epoch",
                "staged_version",
                "staged_score",
                "request_generation",
            )
        }
        if values["staged_version"] is None:
            values["staged_version"] = 0
        return AdmissionResult(
            request_id=values["request_id"],
            namespace_id=values["namespace_id"],
            layer_name=values["layer_name"],
            logical_page_id=values["logical_page_id"],
            action="staging_only",
            copy_completed=False,
            target_block_id=None,
            victim_logical_page_id=None,
            fetch_epoch=values["fetch_epoch"],
            staged_version=values["staged_version"],
            victim_version=None,
            staged_score=values["staged_score"],
            victim_score=None,
            worker_step=0,
            victim_fetch_epoch=None,
            request_generation=values["request_generation"] or 0,
        )

    def record_unified_kv_staged_candidate(self, candidate) -> None:
        """Collect a retained staging candidate without requiring a command."""
        staged = replace(
            self._make_unified_kv_staged_candidate(candidate),
            worker_step=getattr(self, "_unified_kv_worker_step", 0),
        )
        candidates = getattr(self, "_unified_kv_staged_candidates", None)
        if candidates is None:
            candidates = self._unified_kv_staged_candidates = []
        by_identity = getattr(self, "_unified_kv_staged_candidate_by_identity", None)
        if by_identity is None:
            by_identity = self._unified_kv_staged_candidate_by_identity = {
                existing.identity: existing for existing in candidates
            }
        active_generations = getattr(self, "_unified_kv_active_generations", {})
        retired_generations = getattr(self, "_unified_kv_retired_generations", {})
        active_generation = active_generations.get(staged.request_id)
        if (active_generation is None and staged.request_id in retired_generations) or (
            active_generation is not None
            and staged.request_generation != active_generation
        ):
            self.release_unified_kv_staging(
                {(staged.request_id, staged.request_generation)}
            )
            stats = getattr(self, "xfer_stats", None)
            if stats is not None:
                stats.record_admission_worker_rejected()
            return
        existing = by_identity.get(staged.identity)
        if existing is not None:
            if existing != staged:
                raise ValueError(
                    "Conflicting Unified KV staged candidates for "
                    f"identity={staged.identity!r}."
                )
            stats = getattr(self, "xfer_stats", None)
            if stats is not None:
                stats.record_admission_candidate_dedup()
            return
        by_identity[staged.identity] = staged
        candidates.append(staged)
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_candidate()

    def record_unified_kv_staged_candidates(self, candidates) -> None:
        """Collect retained staging candidates from one provider callback."""
        for candidate in candidates:
            self.record_unified_kv_staged_candidate(candidate)

    record_unified_kv_staging_candidate = record_unified_kv_staged_candidate
    record_unified_kv_admission_candidate = record_unified_kv_staged_candidate

    def set_unified_kv_request_generations(self, generations: dict[str, int]) -> None:
        """Publish scheduler generations used to reject stale candidates."""
        previous = getattr(self, "_unified_kv_active_generations", {})
        retired = getattr(self, "_unified_kv_retired_generations", None)
        if retired is None:
            retired = self._unified_kv_retired_generations = {}
        for request_id, generation in previous.items():
            if generations.get(request_id) != generation:
                retired.setdefault(request_id, set()).add(generation)
        self._unified_kv_active_generations = dict(generations)

    def record_unified_kv_admission_backend_duplicate_reads(
        self, count: int = 1
    ) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_backend_duplicate_reads(count)

    def record_unified_kv_admission_copy(
        self, count: int = 1, payload_bytes: int = 0
    ) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_worker_copy(count, payload_bytes)

    def record_unified_kv_admission_retained(
        self, count: int = 1, occupancy: int | None = None
    ) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_worker_retained(count)
            if occupancy is not None:
                stats.set_admission_retained_occupancy(occupancy)

    def record_unified_kv_admission_rejected(self, count: int = 1) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_worker_rejected(count)

    def record_unified_kv_admission_duplicate_read(self, count: int = 1) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_duplicate_read(count)

    def record_unified_kv_admission_retained_hit(self, count: int = 1) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_retained_hit(count)

    def record_unified_kv_admission_retained_release(self, count: int = 1) -> None:
        stats = getattr(self, "xfer_stats", None)
        if stats is not None:
            stats.record_admission_retained_release(count)

    # Short callback spellings used by staging providers.
    record_unified_kv_copy = record_unified_kv_admission_copy
    record_unified_kv_retained = record_unified_kv_admission_retained
    record_unified_kv_rejected = record_unified_kv_admission_rejected
    record_unified_kv_admission_worker_copy = record_unified_kv_admission_copy
    record_unified_kv_admission_worker_retained = record_unified_kv_admission_retained
    record_unified_kv_admission_worker_rejected = record_unified_kv_admission_rejected
    record_unified_kv_duplicate_read = record_unified_kv_admission_duplicate_read
    record_unified_kv_retained_hit = record_unified_kv_admission_retained_hit
    record_unified_kv_retained_release = record_unified_kv_admission_retained_release

    def build_unified_kv_admission_worker_meta(self):
        """Drain completed admissions and staged candidates for this step."""
        from vllm.v1.unified_kv.admission import UnifiedKVAdmissionWorkerMetadata

        admission_results = getattr(self, "_unified_kv_admission_results", None) or []
        staged_candidates = getattr(self, "_unified_kv_staged_candidates", None) or []
        if not admission_results and not staged_candidates:
            return None
        results = tuple(admission_results)
        candidates = tuple(staged_candidates)
        admission_results.clear()
        staged_candidates.clear()
        getattr(self, "_unified_kv_staged_candidate_by_identity", {}).clear()
        fields = getattr(UnifiedKVAdmissionWorkerMetadata, "__dataclass_fields__", {})
        if "staged_candidates" not in fields:
            # Keep older metadata schemas usable while the explicit field is
            # rolled out. Staging-only results still bypass command validation.
            return UnifiedKVAdmissionWorkerMetadata(results=results + candidates)
        return UnifiedKVAdmissionWorkerMetadata(
            results=results, staged_candidates=candidates
        )

    def release_unified_kv_staging(
        self, finished_req_ids: set[str] | set[tuple[str, int]]
    ) -> None:
        """Release retained staging pages by request ID or exact generation."""
        if not finished_req_ids:
            return
        from vllm.v1.unified_kv.staging_registry import (
            release_retained_staging_requests,
        )

        retired_generations = getattr(self, "_unified_kv_retired_generations", {})
        exact_ids = {
            (request_id, generation)
            for request_id in finished_req_ids
            if isinstance(request_id, str)
            for generation in retired_generations.get(request_id, ())
        }
        exact_ids.update(
            identity for identity in finished_req_ids if isinstance(identity, tuple)
        )
        legacy_ids = {
            request_id
            for request_id in finished_req_ids
            if isinstance(request_id, str) and request_id not in retired_generations
        }
        release_retained_staging_requests(exact_ids | legacy_ids)

    def _init_unified_kv_c4a_permutation(self) -> None:
        """Resolve the C4A slot geometry once; fail at startup if it is absent."""
        from vllm.v1.unified_kv.c4a_permutation import (
            PackedSlotRegion,
            build_producer_layer_geometry,
            packed_storage_bytes,
            producer_c4a_permutation_active,
        )
        from vllm.v1.unified_kv.config import get_unified_kv_config

        if self._packed_kv_storage is None or not producer_c4a_permutation_active(
            self.vllm_config, self.kv_cache_config
        ):
            return
        geometry = build_producer_layer_geometry(
            get_unified_kv_config(), self.kv_cache_config
        )
        missing = sorted(geometry.partial_layers - set(self.local_packed_layer_regions))
        if missing:
            raise RuntimeError(
                "UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 needs a packed slot region "
                f"for every C4A layer; missing {missing!r}."
            )
        regions = {
            layer_name: PackedSlotRegion(
                layer_offset_bytes=region.layer_offset_bytes,
                slot_bytes=region.slot_bytes,
                frame_stride_bytes=region.frame_stride_bytes,
            )
            for layer_name, region in self.local_packed_layer_regions.items()
            if layer_name in geometry.partial_layers
        }
        self._c4a_permute_state = (
            geometry,
            packed_storage_bytes(self._packed_kv_storage),
            regions,
        )
        from vllm.v1.unified_kv.c4a_permutation import (
            C4ASwapReadyTable,
            c4a_swap_shm_path,
        )

        shm_path = c4a_swap_shm_path(
            self.engine_id, pipeline_stage(self)[0], self.tp_rank
        )
        self._c4a_swap_shm = C4ASwapReadyTable(shm_path, create=True)
        self._c4a_swap_wait_queue = queue.Queue()
        self._c4a_swap_waiter_thread = threading.Thread(
            target=self._run_c4a_swap_waiter,
            name=f"UKVC4ASwapWaiter-{self.tp_rank}",
            daemon=True,
        )
        self._c4a_swap_waiter_thread.start()

    def _check_unified_kv_row_engine(self) -> None:
        """Fail at startup if this producer's copy engine lacks its row engine.

        The engine starts only when a consumer registers, off the step path,
        where a failure just refuses the pairing.
        """
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (  # noqa: E501
            load_extension,
        )
        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.peer_fetch import (
            PeerFetchRejected,
            producer_row_engine,
            require_row_engine,
        )

        negotiator = getattr(self, "_peer_fetch_negotiator", None)
        if negotiator is None or get_unified_kv_config().role != "producer":
            return
        try:
            layout = negotiator.packed_layout()
        except PeerFetchRejected:
            # No pairing can use this pool, so no engine will start.
            return
        _, row_engine = producer_row_engine(layout, self.device_id)
        require_row_engine(load_extension(), row_engine)

    def _gather_unified_kv_c4a_topk(
        self, local: dict[str, dict[str, list[int]]]
    ) -> list[dict[str, dict[str, list[int]]]]:
        """Return every TP rank's final-prompt top-k, in rank order."""
        if self.world_size == 1:
            return [local]
        gathered: list[Any] = [None] * self.world_size
        torch.distributed.all_gather_object(
            gathered, local, group=get_tp_group().cpu_group
        )
        return gathered

    def _serves_apc_restore(self) -> bool:
        """Whether this producer re-homes displaced pages for its consumers."""
        from vllm.v1.unified_kv.config import get_unified_kv_config

        config = get_unified_kv_config()
        return (
            getattr(self, "_archive", None) is not None
            and config.role == "producer"
            and config.apc_restore
            and config.producer_apc
        )

    def _warm_unified_kv_restore_copy(self) -> None:
        """Compile the restore slot move here rather than in a serving step."""
        if self._packed_kv_storage is None or not self._serves_apc_restore():
            return
        from vllm.v1.unified_kv.c4a_permutation import move_packed_slots

        device = self._packed_kv_storage.device
        for payload in {
            region.payload_bytes for region in self.local_packed_layer_regions.values()
        }:
            scratch = torch.empty(2 * payload, dtype=torch.uint8, device=device)
            move_packed_slots(scratch, np.array([0]), np.array([payload]), payload)
        torch.cuda.synchronize(device)

    def _swapped_slot_groups(
        self, negotiator: Any, slots: tuple[tuple[int, int], ...]
    ) -> tuple[tuple[tuple[int, int], ...], bool]:
        """Map ring ``(layer_ordinal, block)`` slots to ``(group_id, block)``.

        Returns the mapped slots and whether any ordinal had no KV cache
        group, which the caller must treat like a ring overflow.
        """
        if not slots:
            return (), False
        group_by_ordinal = getattr(self, "_swapped_slot_group_by_ordinal", None)
        if group_by_ordinal is None:
            group_by_layer = {
                layer_name: group_id
                for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
                for layer_name in group.layer_names
            }
            group_by_ordinal = {
                ordinal: group_by_layer[layer_name]
                for layer_name, ordinal in (
                    negotiator.packed_layout().layer_index_by_name.items()
                )
                if layer_name in group_by_layer
            }
            self._swapped_slot_group_by_ordinal = group_by_ordinal
        mapped = {
            (group_by_ordinal[ordinal], block_id)
            for ordinal, block_id in slots
            if ordinal in group_by_ordinal
        }
        unmapped = any(ordinal not in group_by_ordinal for ordinal, _ in slots)
        return tuple(mapped), unmapped

    def get_c4a_swap_stream(self) -> Any:
        """Return this worker's high-priority CUDA stream for C4A export-then-swap."""
        state = getattr(self, "_c4a_permute_state", None)
        if state is None:
            return None
        _, storage, _ = state
        if not storage.is_cuda:
            return None
        stream = getattr(self, "_c4a_swap_stream", None)
        if stream is None:
            try:
                stream = torch.cuda.Stream(device=storage.device, priority=-1)
            except Exception:
                stream = torch.cuda.Stream(device=storage.device)
            self._c4a_swap_stream = stream
        return stream

    def is_c4a_swap_ready_for_pfid(self, prefill_request_id: int) -> bool:
        """Whether any pending deferred C4A swap for ``prefill_request_id`` finished."""
        pending_pfids = getattr(self, "_pending_c4a_swap_pfids", None)
        if not pending_pfids:
            return True
        lock = getattr(self, "_pending_c4a_swaps_lock", None)
        pfid = int(prefill_request_id)
        if lock is None:
            return pfid not in pending_pfids
        with lock:
            return pfid not in pending_pfids

    def forget_c4a_swap_pfid(self, prefill_request_id: int) -> None:
        pending_pfids = getattr(self, "_pending_c4a_swap_pfids", None)
        if not pending_pfids:
            return
        lock = getattr(self, "_pending_c4a_swaps_lock", None)
        pfid = int(prefill_request_id)
        if lock is None:
            pending_pfids.discard(pfid)
        else:
            with lock:
                pending_pfids.discard(pfid)

    def _run_c4a_swap_waiter(self) -> None:
        q = self._c4a_swap_wait_queue
        while q is not None:
            item = q.get()
            if item is None:
                q.task_done()
                break
            done_ev, entries = item
            try:
                if done_ev is not None:
                    done_ev.synchronize()
                swap_ts_ns = time.monotonic_ns()
                shm = getattr(self, "_c4a_swap_shm", None)
                pending_lock = getattr(self, "_pending_c4a_swaps_lock", None)
                pending_pfids = getattr(self, "_pending_c4a_swap_pfids", None)
                for entry in entries:
                    pfid = int(entry.get("commit_pfid") or entry["prefill_request_id"])
                    if shm is not None and pfid > 0:
                        shm.mark_ready(pfid)
                    if pending_pfids is not None and pfid > 0:
                        if pending_lock is not None:
                            with pending_lock:
                                pending_pfids.discard(pfid)
                        else:
                            pending_pfids.discard(pfid)
                if unified_kv_worker_rank(self) == 0:
                    for entry in entries:
                        logger.info(
                            "UKV C4A swap_packed_slots: request=%s epoch=%d "
                            "swapped_slots=%d swap_ts_ns=%d",
                            entry["request_id"],
                            entry["epoch"],
                            2 * int(entry["offsets_a"].size),
                            swap_ts_ns,
                        )
            except Exception:
                logger.exception("UKVC4ASwapWaiter failed")
            finally:
                q.task_done()

    def flush_c4a_swap_waiter(self) -> None:
        wait_q = getattr(self, "_c4a_swap_wait_queue", None)
        if wait_q is not None:
            wait_q.join()

    def _apply_unified_kv_c4a_permutations(
        self,
        specs: dict[str, Any],
        candidates: dict[str, dict[str, Any]],
        *,
        forward_done: Any = None,
    ) -> tuple[tuple[str, int, int, int], ...]:
        """Regroup (or prepare deferred swaps of) each spec's private C4A slots.

        The scheduler finalizes warm sets from every rank's top-k concatenated
        in rank order, and ranks need not agree on their top-k, so the ranks
        all-gather theirs first. ``specs`` is identical on every rank, which
        keeps the collective in step. When ``spec.defer_swap`` is True, the
        slot offsets and page-table swaps are stashed in ``_pending_c4a_swaps``
        so handoff store export can stage the pre-swap homogeneous slices first.
        """
        from vllm.v1.unified_kv.c4a_permutation import (
            PERMUTE_VERIFY,
            build_slot_swap_offsets,
            plan_c4a_permutation,
            snapshot_slots,
            swap_packed_slots,
        )

        state = self._c4a_permute_state
        if state is None:
            logger.error(
                "Unified KV C4A permutation requested for %d request(s) but "
                "this worker has no packed C4A geometry.",
                len(specs),
            )
            return ()
        geometry, storage, regions = state
        ranks = self._gather_unified_kv_c4a_topk(
            {
                request_id: {
                    layer_name: list(candidate.compressed_topk_indices)
                    for layer_name, candidate in candidates.get(request_id, {}).items()
                    if layer_name in geometry.partial_layers
                }
                for request_id in specs
            }
        )
        reports: list[tuple[str, int, int, int]] = []
        ran_inline_swap = False
        pending_lock = getattr(self, "_pending_c4a_swaps_lock", None)
        if pending_lock is None:
            pending_lock = self._pending_c4a_swaps_lock = threading.Lock()
        pending_map = getattr(self, "_pending_c4a_swaps", None)
        if pending_map is None:
            pending_map = self._pending_c4a_swaps = {}
        pending_pfids = getattr(self, "_pending_c4a_swap_pfids", None)
        if pending_pfids is None:
            pending_pfids = self._pending_c4a_swap_pfids = set()

        ready_event: Any = forward_done

        for request_id, spec in specs.items():
            try:
                topk_by_layer = {}
                for layer_name in geometry.partial_layers:
                    parts = [rank.get(request_id, {}).get(layer_name) for rank in ranks]
                    if all(part is not None for part in parts):
                        topk_by_layer[layer_name] = np.concatenate(
                            [np.asarray(part, dtype=np.int64) for part in parts]
                        )
                warm_pages_by_layer = geometry.finalize_partial_warm_pages(
                    topk_by_layer,
                    num_prompt_tokens=spec.num_prompt_tokens,
                )
                plan = plan_c4a_permutation(
                    warm_pages_by_layer, spec.num_pages, spec.first_private_page
                )
                row_swaps = (
                    plan.swaps_by_group(geometry.group_id_by_layer)
                    if spec.prefill_request_id > 0
                    else None
                )
                offsets_a, offsets_b, slot_bytes = build_slot_swap_offsets(
                    plan, spec, regions
                )
                if getattr(spec, "defer_swap", False):
                    now = time.monotonic()
                    with pending_lock:
                        stale = [
                            rid
                            for rid, entry in pending_map.items()
                            if now - entry["queued_at"] > 600.0
                        ]
                        for rid in stale:
                            old_pfid = int(pending_map[rid]["prefill_request_id"])
                            if old_pfid > 0:
                                pending_pfids.discard(old_pfid)
                            del pending_map[rid]
                        if spec.prefill_request_id > 0:
                            pending_pfids.add(int(spec.prefill_request_id))
                        pending_map[request_id] = {
                            "request_id": request_id,
                            "epoch": spec.epoch,
                            "prefill_request_id": spec.prefill_request_id,
                            "plan": plan,
                            "spec": spec,
                            "offsets_a": offsets_a,
                            "offsets_b": offsets_b,
                            "slot_bytes": slot_bytes,
                            "row_swaps": row_swaps,
                            "ready_event": ready_event,
                            "queued_at": now,
                        }
                else:
                    ran_inline_swap = True
                    if PERMUTE_VERIFY:
                        before_a = snapshot_slots(storage, offsets_a, slot_bytes)
                        before_b = snapshot_slots(storage, offsets_b, slot_bytes)
                    swap_packed_slots(storage, offsets_a, offsets_b, slot_bytes)
                    if PERMUTE_VERIFY and not (
                        torch.equal(
                            snapshot_slots(storage, offsets_b, slot_bytes), before_a
                        )
                        and torch.equal(
                            snapshot_slots(storage, offsets_a, slot_bytes), before_b
                        )
                    ):
                        raise RuntimeError("swapped slots do not match their sources")
                    # The rows went out with this step, before its forward.
                    negotiator = getattr(self, "_peer_fetch_negotiator", None)
                    if row_swaps is not None and (
                        negotiator is None
                        or not negotiator.permute_page_table_rows(
                            spec.prefill_request_id, row_swaps
                        )
                    ):
                        raise RuntimeError(
                            f"no unbound page-table rows for request "
                            f"{spec.prefill_request_id} to regroup"
                        )
            except Exception:
                logger.exception(
                    "Unified KV C4A permutation failed for request %s; the "
                    "scheduler will fail it closed.",
                    request_id,
                )
                continue
            reports.append(
                (
                    request_id,
                    spec.epoch,
                    unified_kv_worker_rank(self),
                    plan.digest(spec.block_ids),
                )
            )
        if ran_inline_swap and storage.is_cuda:
            # The block ids leave the engine with this step's output; a
            # consumer may read them as soon as it has them.
            done = torch.cuda.Event()
            done.record()
            done.synchronize()
        return tuple(reports)

    def commit_c4a_permutations_now(
        self,
        commits: Sequence[Any],
        discards: Sequence[tuple[str, int]],
        stream: Any = None,
        staged_requests: set[str] | None = None,
    ) -> None:
        """Execute stashed C4A GPU slot swaps after handoff export staging."""
        from dataclasses import replace as dc_replace

        from vllm.v1.unified_kv.c4a_permutation import (
            PERMUTE_VERIFY,
            build_slot_swap_offsets,
            move_packed_slots,
            snapshot_slots,
            swap_packed_slots,
        )
        from vllm.v1.unified_kv.config import get_unified_kv_config

        del staged_requests
        pending_lock = getattr(self, "_pending_c4a_swaps_lock", None)
        pending_map = getattr(self, "_pending_c4a_swaps", None)
        pending_pfids = getattr(self, "_pending_c4a_swap_pfids", None)
        if pending_lock is None or pending_map is None:
            return
        to_apply: list[dict[str, Any]] = []
        deadline = (
            time.monotonic() + 2.0
            if get_unified_kv_config().standalone_c4a_permute and commits
            else 0.0
        )
        while True:
            missing_commit = False
            with pending_lock:
                for req_id, epoch in discards:
                    entry = pending_map.get(req_id)
                    if entry is not None and entry["epoch"] == epoch:
                        if (
                            pending_pfids is not None
                            and entry["prefill_request_id"] > 0
                        ):
                            pending_pfids.discard(int(entry["prefill_request_id"]))
                        del pending_map[req_id]
                for item in commits:
                    req_id = item[0]
                    epoch = int(item[1])
                    entry = pending_map.get(req_id)
                    if entry is None or entry["epoch"] != epoch:
                        missing_commit = True
                if not missing_commit or time.monotonic() >= deadline:
                    for item in commits:
                        cow_copies: tuple[tuple[int, int], ...] = ()
                        new_block_ids: tuple[int, ...] | None = None
                        if len(item) >= 5:
                            req_id, epoch, commit_pfid, cow_copies, new_block_ids = (
                                item[0],
                                int(item[1]),
                                int(item[2]),
                                tuple(item[3] or ()),
                                item[4],
                            )
                        elif len(item) == 3:
                            req_id, epoch, commit_pfid = (
                                item[0],
                                int(item[1]),
                                int(item[2]),
                            )
                        else:
                            req_id, epoch, commit_pfid = item[0], int(item[1]), 0
                        entry = pending_map.get(req_id)
                        if entry is not None and entry["epoch"] == epoch:
                            entry = dict(entry)
                            entry["commit_pfid"] = commit_pfid
                            entry["cow_copies"] = cow_copies
                            entry["new_block_ids"] = new_block_ids
                            pfid = int(commit_pfid or entry["prefill_request_id"])
                            if pending_pfids is not None and pfid > 0:
                                pending_pfids.add(pfid)
                            del pending_map[req_id]
                            to_apply.append(entry)
                    break
            time.sleep(0.0002)
        if not to_apply:
            return
        state = self._c4a_permute_state
        if state is None:
            return
        _, storage, regions = state
        if storage.is_cuda:
            use_stream = stream if stream is not None else self.get_c4a_swap_stream()
            ctx_dev = torch.cuda.device(storage.device)
            ctx_stream = torch.cuda.stream(use_stream)
        else:
            use_stream = None
            ctx_dev = None
            ctx_stream = None

        done_ev: Any = None
        wait_q = getattr(self, "_c4a_swap_wait_queue", None)
        # Standalone helper producers serve remote RDMA imports immediately
        # upon HTTP response return, so their swaps must finish synchronously.
        async_wait = (
            wait_q is not None
            and not PERMUTE_VERIFY
            and not get_unified_kv_config().standalone_c4a_permute
            and storage.is_cuda
            and use_stream is not None
        )

        if ctx_dev is not None and ctx_stream is not None:
            ctx_dev.__enter__()
            ctx_stream.__enter__()
        try:
            frame_stride = (
                next(iter(regions.values())).frame_stride_bytes if regions else 0
            )
            for entry in to_apply:
                ready_ev = entry["ready_event"]
                if ready_ev is not None and use_stream is not None:
                    use_stream.wait_event(ready_ev)
                offsets_a = entry["offsets_a"]
                offsets_b = entry["offsets_b"]
                slot_bytes = entry["slot_bytes"]
                cow_copies = entry.get("cow_copies") or ()
                new_block_ids = entry.get("new_block_ids")
                if cow_copies and frame_stride > 0:
                    src_off = np.asarray(
                        [int(s) * frame_stride for s, _ in cow_copies],
                        dtype=np.int64,
                    )
                    dst_off = np.asarray(
                        [int(d) * frame_stride for _, d in cow_copies],
                        dtype=np.int64,
                    )
                    move_packed_slots(storage, src_off, dst_off, frame_stride)
                if (
                    new_block_ids is not None
                    and entry.get("plan") is not None
                    and entry.get("spec") is not None
                ):
                    offsets_a, offsets_b, slot_bytes = build_slot_swap_offsets(
                        entry["plan"],
                        dc_replace(entry["spec"], block_ids=tuple(new_block_ids)),
                        regions,
                    )
                if PERMUTE_VERIFY:
                    before_a = snapshot_slots(storage, offsets_a, slot_bytes)
                    before_b = snapshot_slots(storage, offsets_b, slot_bytes)
                swap_packed_slots(storage, offsets_a, offsets_b, slot_bytes)
                if PERMUTE_VERIFY and not (
                    torch.equal(
                        snapshot_slots(storage, offsets_b, slot_bytes), before_a
                    )
                    and torch.equal(
                        snapshot_slots(storage, offsets_a, slot_bytes), before_b
                    )
                ):
                    raise RuntimeError("swapped slots do not match their sources")
                row_swaps = entry["row_swaps"]
                negotiator = getattr(self, "_peer_fetch_negotiator", None)
                if row_swaps is not None and (
                    negotiator is None
                    or not negotiator.permute_page_table_rows(
                        entry["prefill_request_id"], row_swaps
                    )
                ):
                    raise RuntimeError(
                        f"no unbound page-table rows for request "
                        f"{entry['prefill_request_id']} to regroup"
                    )
            if storage.is_cuda and use_stream is not None:
                done_ev = torch.cuda.Event()
                done_ev.record(use_stream)
                if not async_wait:
                    done_ev.synchronize()
        finally:
            if ctx_stream is not None:
                ctx_stream.__exit__(None, None, None)
            if ctx_dev is not None:
                ctx_dev.__exit__(None, None, None)

        if async_wait and wait_q is not None:
            wait_q.put((done_ev, to_apply))
            return

        swap_ts_ns = time.monotonic_ns()
        shm = getattr(self, "_c4a_swap_shm", None)
        for entry in to_apply:
            pfid = int(entry.get("commit_pfid") or entry["prefill_request_id"])
            if shm is not None and pfid > 0:
                shm.mark_ready(pfid)
            if pending_pfids is not None and pfid > 0:
                with pending_lock:
                    pending_pfids.discard(pfid)
        if unified_kv_worker_rank(self) == 0:
            for entry in to_apply:
                logger.info(
                    "UKV C4A swap_packed_slots: request=%s epoch=%d "
                    "swapped_slots=%d swap_ts_ns=%d",
                    entry["request_id"],
                    entry["epoch"],
                    2 * int(entry["offsets_a"].size),
                    swap_ts_ns,
                )

    def _poll_notifs_until_gpu_idle(self) -> None:
        """Handle notifications while this step's GPU work runs.

        Owner binds and warm completions then round-trip within the step
        instead of waiting for the next one, and a warm release recorded here
        leaves with this step's output. Side RPCs (handoff exports, page-table
        installs) queued behind later steps also start here.
        """
        from vllm.v1.worker import side_rpc

        poll = getattr(self, "_stash_new_notifs", None)
        if poll is None or not torch.cuda.is_available():
            return
        done = torch.cuda.Event()
        done.record()
        while not done.query():
            side_rpc.poll()
            poll()
            time.sleep(0.002)
        side_rpc.poll()
        poll()

    def build_connector_worker_meta(self, c4a_permutes: dict[str, Any] | None = None):
        """Build producer-side Unified KV warm metadata at the wire boundary."""
        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.warm_metadata import (
            UnifiedKVWarmPageWorkerMetadata,
            get_unified_kv_warm_page_collector,
        )

        config = get_unified_kv_config()
        archive = getattr(self, "_archive", None)
        archive_events = archive.take_events() if archive is not None else ()
        if not config.enabled or config.role != "producer":
            if archive_events:
                return UnifiedKVWarmPageWorkerMetadata.from_candidates(
                    {},
                    worker_ranks=(unified_kv_worker_rank(self),),
                    expected_workers=unified_kv_world_size(self),
                    archive_events=archive_events,
                )
            return None
        # The last stage waits for the step's sampled tokens anyway, and a
        # report thread holding the GIL would slow that critical path: there
        # the report runs on the model thread once the drafter is queued.
        asynchronous = step_report.active()
        last_stage = get_pp_group().is_last_rank
        if _POLL_NOTIFS_WHILE_BUSY and not asynchronous:
            self._poll_notifs_until_gpu_idle()
        candidates = get_unified_kv_warm_page_collector().take_all()
        releases = tuple(
            self._unified_kv_warm_releases.pop(identity)
            for identity in sorted(self._unified_kv_warm_releases)
        )
        swapped_blocks: tuple[tuple[int, int], ...] = ()
        ring_overflowed = False
        if config.producer_apc:
            negotiator = getattr(self, "_peer_fetch_negotiator", None)
            if negotiator is not None:
                if asynchronous:
                    # The copy engine writes the ring; this step's forward
                    # does not, so the read need not wait for it.
                    ring_stream = getattr(self, "_swapped_ring_stream", None)
                    if ring_stream is None:
                        ring_stream = self._swapped_ring_stream = torch.cuda.Stream()
                    with torch.cuda.stream(ring_stream):
                        slots, ring_overflowed = negotiator.drain_swapped_block_rings()
                else:
                    slots, ring_overflowed = negotiator.drain_swapped_block_rings()
                swapped_blocks, unmapped = self._swapped_slot_groups(negotiator, slots)
                ring_overflowed = ring_overflowed or unmapped
                if ring_overflowed:
                    logger.error(
                        "Unified KV producer APC eviction ring overflowed: "
                        "some writeback-swapped blocks are unrecoverable, so "
                        "the scheduler must conservatively clear the "
                        "producer-side prefix cache."
                    )
        if (
            not candidates
            and not releases
            and not swapped_blocks
            and not archive_events
            # Every rank must reach the permutation's collective.
            and not c4a_permutes
        ):
            if ring_overflowed:
                # Overflow must reach the scheduler even with no warm traffic.
                return UnifiedKVWarmPageWorkerMetadata.from_candidates(
                    {},
                    releases=(),
                    worker_ranks=(unified_kv_worker_rank(self),),
                    expected_workers=unified_kv_world_size(self),
                    swapped_ring_overflowed=True,
                )
            return None
        fields = dict(
            releases=releases,
            worker_ranks=(unified_kv_worker_rank(self),),
            expected_workers=unified_kv_world_size(self),
            swapped_blocks=swapped_blocks,
            swapped_ring_overflowed=ring_overflowed,
            archive_events=archive_events,
        )
        if asynchronous and (candidates or c4a_permutes):
            forward_done = torch.cuda.Event()
            forward_done.record()
            defer = step_report.defer_inline if last_stage else step_report.submit
            return defer(
                self._finish_unified_kv_worker_meta,
                forward_done,
                candidates,
                c4a_permutes,
                fields,
            )
        sync_forward_done: torch.cuda.Event | None = None
        if c4a_permutes and torch.cuda.is_available():
            sync_forward_done = torch.cuda.Event()
            sync_forward_done.record()
        return self._finish_unified_kv_worker_meta(
            sync_forward_done, candidates, c4a_permutes, fields
        )

    def _finish_unified_kv_worker_meta(
        self,
        forward_done: torch.cuda.Event | None,
        candidates: dict[str, dict[str, Any]],
        c4a_permutes: dict[str, Any] | None,
        fields: dict[str, Any],
    ):
        """Read the step's candidates back and apply its C4A permutations."""
        from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata

        if forward_done is not None:
            torch.cuda.current_stream().wait_event(forward_done)
        meta = UnifiedKVWarmPageWorkerMetadata.from_candidates(candidates, **fields)
        if c4a_permutes:
            meta = replace(
                meta,
                c4a_permutations=self._apply_unified_kv_c4a_permutations(
                    c4a_permutes, meta.candidates, forward_done=forward_done
                ),
            )
        return meta

    def record_unified_kv_warm_release(self, **kwargs: Any) -> None:
        """Retain an idempotent producer-side warm ownership acknowledgement."""
        from vllm.v1.unified_kv import ctrl_channel
        from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmRelease

        release = UnifiedKVWarmRelease(**kwargs)
        if ctrl_channel.ENABLED:
            ctrl_channel.init_sender(self.vllm_config)
            ctrl_channel.send_warm_release(
                release,
                rank=unified_kv_worker_rank(self),
                world=unified_kv_world_size(self),
            )
            return
        existing = self._unified_kv_warm_releases.get(release.identity)
        if existing is not None and existing != release:
            raise RuntimeError(
                f"Conflicting Unified KV warm release {release.identity!r}."
            )
        self._unified_kv_warm_releases[release.identity] = release

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the connector.
        """
        # Clear stats for next iteration
        if not self.xfer_stats.is_empty():
            stats = self.xfer_stats.clone_and_reset()
            self._merge_writeback_interval(stats)
            return stats
        return None

    def _merge_writeback_interval(self, stats: KVConnectorStats) -> None:
        """Attach conservation writeback counters as an admission interval.

        Coordinator counters are cumulative, so the interval reports deltas;
        the in-flight count is point-in-time and reported as-is.
        """
        from vllm.v1.unified_kv.replacement import pending_writeback_metrics

        totals = pending_writeback_metrics()
        last = getattr(self, "_writeback_metrics_last", None) or {}
        interval = {
            "writeback_committed": totals["committed"] - last.get("committed", 0),
            "writeback_pending": totals["pending"],
            "writeback_transient_fallbacks": totals["transient_fallbacks"]
            - last.get("transient_fallbacks", 0),
            "writeback_descriptor_fallbacks": totals["descriptor_fallbacks"]
            - last.get("descriptor_fallbacks", 0),
            "writeback_bounded_wait_count": totals["bounded_wait_count"]
            - last.get("bounded_wait_count", 0),
            "writeback_bounded_wait_time_ns": totals["bounded_wait_time_ns"]
            - last.get("bounded_wait_time_ns", 0),
        }
        self._writeback_metrics_last = dict(totals)
        if any(interval.values()):
            stats.data.setdefault("admission_intervals", []).append(interval)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Return and clear the set of block IDs that failed to load.

        This is called by the scheduler to identify blocks that need
        to be retried after a NIXL transfer failure.
        """
        # Drain the queue (thread-safe, no lock needed).
        result: set[int] = set()
        while not self._invalid_block_ids.empty():
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def _evict_stale_engines(self) -> None:
        """Scan for and evict remote engines that have exceeded their TTL.

        Called from the main thread in when a new remote engine appears.
        We can only go OOM as we discover and register a new remote, therefore we make
        sure we clean up stale engine data structures before then. This invariant
        prevents us from using background threads, though memory usage is not guaranteed
        to be "optimal" until a new handshake is performed.

        Engines with active transfers or pending handshakes cannot be stale:
        - Active transfers touch _engine_last_active in start_load_kv.
        - Pending handshakes don't have an _engine_last_active entry yet
        """
        # NOTE (NickLucche): This does NOT currently prevent OOMing if a huge number
        # of remote engines is registered all at once (adding a background cleanup
        # thread wouldnt help either).
        # If that scenario is plausible, we can follow up with an LRU eviction policy.
        if self._engine_ttl <= 0:
            return

        now = time.perf_counter()
        active_demand_engines = {
            meta.remote.engine_id
            for meta in getattr(self, "_demand_fetch_requests", {}).values()
            if meta.remote is not None
        }
        archive = getattr(self, "_archive", None)
        negotiator = getattr(self, "_peer_fetch_negotiator", None)
        for eid, last_active in list(self._engine_last_active.items()):
            if eid in active_demand_engines:
                continue
            if archive is not None and archive.holds_engine(eid):
                continue
            if negotiator is not None and negotiator.serves_consumer(eid):
                continue
            if now - last_active > self._engine_ttl:
                self._cleanup_remote_engine(eid)

    def _cleanup_remote_engine(
        self, engine_id: EngineId, *, log_eviction: bool = True
    ) -> None:
        """Remove all state for a single remote engine.

        Releases NIXL resources (dlist handles, remote agents) and clears
        all per-engine data structures. Used by both TTL eviction and
        shutdown.
        """
        assert engine_id in self._remote_agents

        with self._nixl_lock:
            for handle in self.dst_xfer_side_handles.pop(engine_id).values():
                self.nixl_wrapper.release_dlist_handle(handle)
            for handle in self.remote_packed_layer_xfer_handles.pop(
                engine_id, {}
            ).values():
                self.nixl_wrapper.release_dlist_handle(handle)
            self.remote_packed_layer_regions.pop(engine_id, None)
            for agent_name in self._remote_agents.pop(engine_id).values():
                self.nixl_wrapper.remove_remote_agent(agent_name)

        del self.kv_caches_base_addr[engine_id]
        del self.dst_num_blocks[engine_id]
        del self.tp_mappings[engine_id]
        if self.transfer_topo is not None:
            self.transfer_topo.unregister_remote_engine(engine_id)

        last_active = self._engine_last_active.pop(engine_id)
        if log_eviction:
            logger.info(
                "Evicted stale remote engine %s (inactive for %.1fs).",
                engine_id,
                time.perf_counter() - last_active,
            )

    def __del__(self):
        self.shutdown()

    def shutdown(self):
        """Shutdown the connector worker."""
        if not hasattr(self, "_handshake_initiation_executor"):
            # error happens during init, no need to shutdown
            return
        wait_q = getattr(self, "_c4a_swap_wait_queue", None)
        if wait_q is not None:
            wait_q.put(None)
            waiter = getattr(self, "_c4a_swap_waiter_thread", None)
            if waiter is not None:
                waiter.join(timeout=2.0)
            self._c4a_swap_wait_queue = None
        swap_shm = getattr(self, "_c4a_swap_shm", None)
        if swap_shm is not None:
            swap_shm.unlink()
            self._c4a_swap_shm = None
        self._handshake_initiation_executor.shutdown(wait=False)
        with self._nixl_lock:
            for handles in self._recving_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._recving_transfers.clear()
            for handle in getattr(self, "_active_demand_fetch_handles", set()):
                self.nixl_wrapper.release_xfer_handle(handle)
            getattr(self, "_active_demand_fetch_handles", set()).clear()
            if self.local_packed_layer_xfer_handle is not None:
                self.nixl_wrapper.release_dlist_handle(
                    self.local_packed_layer_xfer_handle
                )
                self.local_packed_layer_xfer_handle = None
            for handle in self._staging_local_dlist_handles:
                self.nixl_wrapper.release_dlist_handle(handle)
            self._staging_local_dlist_handles.clear()
            for handle in self.src_xfer_handles_by_block_size.values():
                self.nixl_wrapper.release_dlist_handle(handle)
            self.src_xfer_handles_by_block_size.clear()
            for handles in self.src_xfer_handles_by_tp_ratio.values():
                for handle in handles:
                    self.nixl_wrapper.release_dlist_handle(handle)
            self.src_xfer_handles_by_tp_ratio.clear()
            for engine_id in list(self._remote_agents):
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            for desc in self._registered_descs:
                self.nixl_wrapper.deregister_memory(desc)
            self._registered_descs.clear()
