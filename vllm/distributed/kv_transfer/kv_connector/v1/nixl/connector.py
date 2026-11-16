# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL connector facades.

This module hosts the thin facade classes that vLLM's KV-connector layer
instantiates. Almost all the real work lives in the per-mode scheduler
and worker classes; the connector classes here only forward calls.

* :class:`NixlBaseConnector` – common logic shared by pull and push.
* :class:`NixlPullConnector` – pull-based (READ) KV transfer.
* :class:`NixlPushConnector` – push-based (WRITE) KV transfer.
* ``NixlConnector`` – backward-compatible alias for :class:`NixlPullConnector`.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    get_current_attn_backend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
    NixlPromMetrics,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata
from vllm.v1.attention.backends.utils import get_kv_cache_layout
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
    from vllm.v1.unified_kv.staging import StagingArena
    from vllm.v1.unified_kv.staging_fetch import (
        StagingPageGeometry,
        UnifiedKVStagingFetchBackend,
    )

logger = init_logger(__name__)


class NixlBaseConnector(KVConnectorBase_V1, SupportsHMA):
    """Base connector with common logic shared by pull and push modes."""

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        if any(
            [
                isinstance(group.kv_cache_spec, MambaSpec)
                for group in self.kv_cache_config.kv_cache_groups
            ]
        ):
            # Hybrid SSM models do not yet support cross-layer layout
            return False

        backend = get_current_attn_backend(self._vllm_config)
        if backend.get_name() not in (
            "FLASH_ATTN",
            "FLASHINFER",
            "TRITON_ATTN",
        ):
            return False

        # For now there is no benefit to run cross layers when backend
        # does not support on HND
        if get_kv_cache_layout() != "HND":
            return False

        extra_config = self.kv_transfer_config.kv_connector_extra_config
        return (
            str(extra_config.get("enable_cross_layers_blocks", "False")).lower()
            == "true"
        )

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None

        if vllm_config.kv_transfer_config.kv_role == "kv_both":
            logger.warning_once(
                "Using kv_role='kv_both' with NixlConnector is deprecated "
                "and will be removed in a future release. Please set "
                "kv_role='kv_producer' for prefill instances and "
                "kv_role='kv_consumer' for decode instances. "
            )

        self.kv_cache_config = kv_cache_config
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id
        self.kv_transfer_config = vllm_config.kv_transfer_config
        # Subclasses must set self.connector_scheduler and self.connector_worker
        self.connector_scheduler: NixlBaseConnectorScheduler | None = None
        self.connector_worker: NixlBaseConnectorWorker | None = None

    ############################################################
    # Class Methods
    ############################################################
    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            logger.warning_once(
                "Unable to detect current VLLM config. "
                "Fallback to default kv cache layout."
            )
            return None
        use_mla = vllm_config.model_config.use_mla
        if use_mla:
            # return None when we have mla
            # as the layout should not matter in that case,
            # which fallback to the default behavior.
            return None
        logger.info_once(
            "NixlConnector setting KV cache layout to HND for better xfer performance."
        )
        return "HND"

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        commands = getattr(connector_metadata, "unified_kv_admission_commands", None)
        self.bind_unified_kv_admission_commands(commands)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def queue_unified_kv_admission_commands(self, metadata: object | None) -> None:
        super().queue_unified_kv_admission_commands(metadata)
        if self.connector_scheduler is not None:
            self.connector_scheduler.queue_unified_kv_admission_commands(metadata)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def update_connector_worker_meta(
        self, worker_meta: KVConnectorWorkerMetadata | None
    ) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_worker_meta(worker_meta)

    def take_unified_kv_warm_releases(self) -> tuple[object, ...]:
        if self.connector_scheduler is None:
            return ()
        return self.connector_scheduler.take_unified_kv_warm_releases()

    def take_unified_kv_swapped_blocks(self) -> tuple[set[tuple[int, int]], bool]:
        if self.connector_scheduler is None:
            return set(), False
        return self.connector_scheduler.take_unified_kv_swapped_blocks()

    def advance_unified_kv_archives(
        self, kv_cache_manager, requests, reserved_blocks
    ) -> None:
        scheduler = self.connector_scheduler
        archive = getattr(scheduler, "_archive", None)
        if archive is not None:
            archive.advance(kv_cache_manager, requests, reserved_blocks)

    def take_unified_kv_finalized_prefixes(self) -> tuple[Any, ...]:
        if self.connector_scheduler is None:
            return ()
        return self.connector_scheduler.take_unified_kv_finalized_prefixes()

    def prepare_unified_kv_archives(self, metadata, snapshot) -> None:
        worker = self.connector_worker
        prepare = getattr(worker, "prepare_unified_kv_archives", None)
        if prepare is not None:
            prepare(metadata, snapshot)

    def get_unified_kv_producer_handoff(self, request_id: str):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.get_unified_kv_producer_handoff(request_id)

    def prepare_unified_kv_producer_handoff(self, request: "Request"):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.prepare_unified_kv_producer_handoff(request)

    @property
    def unified_kv_c4a_permute_enabled(self) -> bool:
        return (
            self.connector_scheduler is not None
            and self.connector_scheduler.unified_kv_c4a_permute_enabled
        )

    def queue_unified_kv_c4a_permute(self, request_id: str, **kwargs: Any):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.queue_unified_kv_c4a_permute(
            request_id, **kwargs
        )

    def discard_unified_kv_c4a_permute(self, request_id: str):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.discard_unified_kv_c4a_permute(request_id)

    def plan_unified_kv_producer_layout(self, request: "Request"):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.plan_unified_kv_producer_layout(request)

    def commit_unified_kv_c4a_permute(
        self,
        request_id: str,
        *,
        has_swaps: bool = True,
        cow_copies: tuple[tuple[int, int], ...] = (),
        new_block_ids: tuple[int, ...] | None = None,
    ) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.commit_unified_kv_c4a_permute(
                request_id,
                has_swaps=has_swaps,
                cow_copies=cow_copies,
                new_block_ids=new_block_ids,
            )

    def pop_pending_c4a_permute_actions(self):
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.pop_pending_c4a_permute_actions()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.
        """
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """Serve every pipeline stage's agent metadata on the side channel."""
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata_pp_aware(metadata)

    def pop_pending_peer_fetch_installs(
        self,
    ) -> tuple[dict[int, BlockIds], tuple[int, ...], dict[int, str]] | None:
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.pop_pending_peer_fetch_installs()

    def record_published_c4a_bundle_frames(
        self,
        request_id: str,
        bundle_frames: tuple[int, ...],
        first_private_page: int,
    ) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.record_published_c4a_bundle_frames(
                request_id, bundle_frames, first_private_page
            )

    def pop_pending_oob_import_reads(self) -> object | None:
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.pop_pending_oob_import_reads()

    def pop_pending_oob_send_leases(self) -> tuple[dict[str, float], tuple[str, ...]]:
        if self.connector_scheduler is None:
            return {}, ()
        return self.connector_scheduler.pop_pending_oob_send_leases()

    def poll_late_recv(self, wait_s: float = 0.0) -> tuple[set[str], set[int]]:
        if self.connector_worker is None:
            return set(), set()
        poll = getattr(self.connector_worker, "poll_late_recv", None)
        if poll is None:
            return set(), set()
        return poll(wait_s)

    def hold_peer_fetch_binding(self, request_id: str) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.hold_peer_fetch_binding(request_id)

    @property
    def unified_kv_early_peer_fetch_install(self) -> str:
        if self.connector_scheduler is None:
            return "0"
        return self.connector_scheduler.early_peer_fetch_install_mode

    def queue_early_peer_fetch_install(
        self,
        request_id: str,
        block_ids: tuple[list[int], ...],
        *,
        export_expected: bool,
    ) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.queue_early_peer_fetch_install(
                request_id, block_ids, export_expected=export_expected
            )

    def settle_early_peer_fetch_install(
        self, request_id: str, export_queued: bool
    ) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.settle_early_peer_fetch_install(
                request_id, export_queued
            )

    def discard_early_peer_fetch_install(self, request_id: str) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.discard_early_peer_fetch_install(request_id)

    ############################################################
    # Worker Side Methods
    ############################################################
    def apply_peer_fetch_installs_now(
        self,
        installs: dict[int, BlockIds],
        removals: tuple[int, ...],
        export_holds: dict[int, str] | None = None,
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.apply_peer_fetch_installs_now(
                installs, removals, export_holds
            )

    def get_c4a_swap_stream(self) -> Any:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_c4a_swap_stream()

    def commit_c4a_permutations_now(
        self,
        commits: Any,
        discards: Any,
        stream: Any = None,
        staged_requests: set[str] | None = None,
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.commit_c4a_permutations_now(
                commits, discards, stream=stream, staged_requests=staged_requests
            )

    def submit_handoff_and_c4a_swaps_now(
        self, exports: object, commits: Any, discards: Any
    ) -> None:
        del exports
        stream = self.get_c4a_swap_stream()
        self.commit_c4a_permutations_now(commits, discards, stream=stream)

    def bind_unified_kv_admission_commands(self, metadata) -> None:
        super().bind_unified_kv_admission_commands(metadata)
        if self.connector_worker is not None:
            self.connector_worker.bind_unified_kv_admission_commands(metadata)

    def get_unified_kv_admission_command(self, identity):
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_unified_kv_admission_command(identity)

    def get_unified_kv_admission_commands(self, identities):
        if self.connector_worker is None:
            return (None,) * len(identities)
        return self.connector_worker.get_unified_kv_admission_commands(identities)

    def record_unified_kv_admission_result(self, result: object) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_result(result)

    def record_unified_kv_staged_candidate(self, candidate: object) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_staged_candidate(candidate)

    def record_unified_kv_staged_candidates(self, candidates) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_staged_candidates(candidates)

    def record_unified_kv_admission_backend_duplicate_reads(
        self, count: int = 1
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_backend_duplicate_reads(
                count
            )

    def record_unified_kv_admission_copy(
        self, count: int = 1, payload_bytes: int = 0
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_copy(count, payload_bytes)

    def record_unified_kv_admission_retained(
        self, count: int = 1, occupancy: int | None = None
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_retained(count, occupancy)

    def record_unified_kv_admission_rejected(self, count: int = 1) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_rejected(count)

    def record_unified_kv_admission_duplicate_read(self, count: int = 1) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_duplicate_read(count)

    def record_unified_kv_admission_retained_hit(self, count: int = 1) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_retained_hit(count)

    def record_unified_kv_admission_retained_release(self, count: int = 1) -> None:
        if self.connector_worker is not None:
            self.connector_worker.record_unified_kv_admission_retained_release(count)

    record_unified_kv_copy = record_unified_kv_admission_copy
    record_unified_kv_retained = record_unified_kv_admission_retained
    record_unified_kv_rejected = record_unified_kv_admission_rejected
    record_unified_kv_admission_worker_copy = record_unified_kv_admission_copy
    record_unified_kv_admission_worker_retained = record_unified_kv_admission_retained
    record_unified_kv_admission_worker_rejected = record_unified_kv_admission_rejected
    record_unified_kv_duplicate_read = record_unified_kv_admission_duplicate_read
    record_unified_kv_retained_hit = record_unified_kv_admission_retained_hit
    record_unified_kv_retained_release = record_unified_kv_admission_retained_release

    def set_unified_kv_request_generations(self, generations: dict[str, int]) -> None:
        if self.connector_worker is not None:
            self.connector_worker.set_unified_kv_request_generations(generations)

    def release_unified_kv_staging(
        self, finished_req_ids: set[str] | set[tuple[str, int]]
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.release_unified_kv_staging(finished_req_ids)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def register_cross_layers_kv_cache(
        self, kv_cache: torch.Tensor, attn_backend: type[AttentionBackend]
    ):
        assert self.connector_worker is not None
        self.connector_worker.register_cross_layers_kv_caches(kv_cache)

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        assert self.connector_worker is not None
        self.connector_worker.set_host_xfer_buffer_ops(copy_operation)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get block IDs that failed to load via NIXL."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    def build_connector_worker_meta(self):
        if self.connector_worker is None:
            return None
        metadata = getattr(self, "_connector_metadata", None)
        c4a_permutes = getattr(metadata, "unified_kv_c4a_permutes", None)
        if c4a_permutes:
            warm_meta = self.connector_worker.build_connector_worker_meta(
                c4a_permutes=c4a_permutes
            )
        else:
            warm_meta = self.connector_worker.build_connector_worker_meta()
        build_admission_meta = getattr(
            self.connector_worker, "build_unified_kv_admission_worker_meta", None
        )
        admission_meta = (
            None if build_admission_meta is None else build_admission_meta()
        )
        if warm_meta is None:
            return admission_meta
        if admission_meta is None:
            return warm_meta
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
            MultiKVConnectorWorkerMetadata,
        )

        return MultiKVConnectorWorkerMetadata(metadata=(warm_meta, admission_meta))

    def build_unified_kv_admission_worker_meta(self):
        if self.connector_worker is None:
            return None
        build_meta = getattr(
            self.connector_worker,
            "build_unified_kv_admission_worker_meta",
            None,
        )
        if build_meta is None:
            return None
        return build_meta()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            NixlKVConnectorStats(data=data)
            if data is not None
            else NixlKVConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return NixlPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """NixlConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """NixlConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        if self.connector_worker.use_host_buffer and self.connector_worker.copy_blocks:
            self.connector_worker.save_kv_to_host(self._connector_metadata)

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.has_pending_push_work()
        return False

    def shutdown(self):
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """
        Get the KVConnector handshake metadata for this connector.
        This metadata is used for out-of-band connector handshake
        between P/D workers.

        Returns:
            KVConnectorHandshakeMetadata: the handshake metadata.
            None if no handshake metadata is available.
        """
        assert self.connector_worker is not None
        return self.connector_worker.xfer_handshake_metadata


class NixlPullConnector(NixlBaseConnector):
    """Pull-based (READ) NIXL KV transfer connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlPullConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = NixlPullConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    def create_unified_kv_staging_fetch_backend(
        self,
        *,
        arena: "StagingArena",
        layer_geometries: Mapping[str, "StagingPageGeometry"],
    ) -> "UnifiedKVStagingFetchBackend | None":
        if self.connector_worker is None:
            return None
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.staging_fetch import (
            NixlUnifiedKVStagingFetchBackend,
        )

        return NixlUnifiedKVStagingFetchBackend(
            self.connector_worker, arena, layer_geometries
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self.connector_worker, NixlPullConnectorWorker)
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)


class NixlPushConnector(NixlBaseConnector):
    """Push-based (WRITE) NIXL KV transfer connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        from vllm.v1.unified_kv.config import get_unified_kv_config

        if get_unified_kv_config().split_attention_enabled:
            raise RuntimeError(
                "Unified KV partial residency requires the NixlConnector "
                "Pull/READ path; NixlPushConnector is not supported."
            )
        self.connector_scheduler: NixlPushConnectorScheduler | None = None
        self.connector_worker: NixlPushConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlPushConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = NixlPushConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Drive push processing on the worker.

        The worker enqueues registrations / finished blocks for the
        background ``nixl-push-writer`` thread; the writer issues the
        WRITE transfers and polls NIXL notifs without further
        engine-thread involvement.
        """
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)


# Backward compatibility: NixlConnector is the pull-based connector.
NixlConnector = NixlPullConnector


__all__ = [
    "NixlBaseConnector",
    "NixlConnector",
    "NixlPullConnector",
    "NixlPushConnector",
]
