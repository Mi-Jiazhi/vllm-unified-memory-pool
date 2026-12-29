# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import math
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import vllm.envs as envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsManager,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import (
    KVCacheBlocks,
    KVCacheManager,
    KVCacheRequestUnschedulableError,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched import ukv_req_trace
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    engine_step_trace,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.unified_kv import ctrl_channel
from vllm.v1.unified_kv.admission import (
    UnifiedKVAdmissionCommandMetadata,
    UnifiedKVAdmissionWorkerMetadata,
    admission_command_from_result,
)
from vllm.v1.unified_kv.c4a_permutation import (
    C4A_PERMUTATION_STATS,
    C4APermutationMismatch,
    plan_c4a_permutation,
)
from vllm.v1.unified_kv.config import (
    PREEMPTED_STOP_REASON,
    drain_before_schedule_enabled,
    fit_chunks_to_kv_enabled,
    get_unified_kv_config,
    load_lookahead_steps,
    post_dispatch_items,
    preempt_resubmit_enabled,
)
from vllm.v1.unified_kv.decode_cache import AdmissionPlan
from vllm.v1.unified_kv.finalize import UnifiedKVHandoffPrefix
from vllm.v1.unified_kv.handoff import get_unified_kv_request_handoff
from vllm.v1.unified_kv.import_handoff import (
    imported_c4a_bundle_frames,
    imported_warm_pages,
    is_unified_kv_import,
)
from vllm.v1.unified_kv.leash_ledger import (
    LEASH_REDIRECT_STOP_REASON,
    LeashLedger,
)
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap
from vllm.v1.unified_kv.replacement import (
    ReplacementTransaction,
    ReplacementTransactionKey,
)
from vllm.v1.unified_kv.residency import ResidencyKey
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)

# See pull_scheduler._PREEMPT_TRACE: same switch, used here to log the exact
# step at which a producer releases a request's prompt KV.
_PREEMPT_TRACE = os.environ.get("UNIFIED_KV_PREEMPT_TRACE") == "1"
# Seconds with nothing running before a loaded waiting request's KV is freed
# (0 disables).
_STALL_EVICT_S = float(os.environ.get("VLLM_SCHED_STALL_EVICT_S", "10"))
_ALLOC_TRACE = os.environ.get("UNIFIED_KV_ALLOC_TRACE") == "1"
# UNIFIED_KV_HIT_PROBE=1 logs, per new request, its local and external hits
# and what blocks a longer local hit (see KVCacheCoordinator.probe_cache_hit).
_HIT_PROBE = os.environ.get("UNIFIED_KV_HIT_PROBE") == "1"
# UNIFIED_KV_FIT_CHUNKS_TO_KV: smallest cut chunk, and its granularity.
_FIT_CHUNK_MIN_TOKENS = 256
_FIT_CHUNK_ALIGN = 64


class Scheduler(SchedulerInterface):
    _ukv_trace: ukv_req_trace.UnifiedKVRequestTrace | None = None
    _ukv_ctrl: ctrl_channel.ControlReceiver | None = None
    _ukv_cmd: ctrl_channel.CommandPublisher | None = None
    _ukv_load_ranks: dict[str, set[int]] | None = None
    _ukv_load_invalid_blocks: dict[str, set[int]] | None = None
    _ukv_census_calls = 0
    _fit_chunks_to_kv = False
    _preempt_resubmit = False
    _debug_preempt_every = 0
    _c4a_permute_keys = "swap"
    _post_dispatch_items: frozenset[str] = frozenset()

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        # Track requests scheduled in prior step (MRV1-only).
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens is not None
            else self.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )
        # Diffusion models may not sample any tokens for a denoising step.
        self.num_sampled_tokens_per_step = (
            1 if not vllm_config.model_config.is_diffusion else 0
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        self.defer_block_free = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

            # With overlapping batches (async scheduling or PP), a step may
            # still be writing a freed request's KV blocks. A consumer KV
            # Connector can reallocate and fill those blocks via a load that
            # isn't ordered against that write, so defer freeing them.
            multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
            if multiple_inflight_batches and kv_transfer_config.is_kv_consumer:
                self.defer_block_free = True

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Admission errors are retained until the matching SchedulerOutput is
        # processed, which keeps async scheduling steps correctly associated.
        self._pending_request_errors: dict[str, Request] = {}
        # Validated worker admission results are retained as a diagnostic queue.
        # They are intentionally not applied to block tables or residency state.
        self._pending_admission_results: deque[object] = deque()
        self._admission_result_identities: set[tuple] = set()
        self._staged_candidate_identities: set[tuple] = set()
        self._last_admission_worker_meta: object | None = None
        self._queued_admission_command_identities: set[tuple] = set()
        self._queued_admission_targets: set[tuple[int, int]] = set()
        self._queued_admission_target_by_identity: dict[tuple, tuple[int, int]] = {}
        # Scheduler-side counters are merged with worker interval snapshots and
        # exposed through the engine utility API.
        self._unified_kv_reconcile_diag_seen: dict[int, dict[str, int]] = {}
        self._unified_kv_admission_runtime: dict[str, int] = {
            "queued_commands": 0,
            "scheduler_commits": 0,
            "rejected_stale": 0,
            "stale_request": 0,
            "candidate_generation_stale": 0,
            "candidate_reconcile_reject": 0,
            "candidate_no_install_target": 0,
            "candidate_plan_exception": 0,
            "install_validate_reject": 0,
            "install_commit_reject": 0,
            "candidate_dedup": 0,
            "install_ack_dedup": 0,
            "worker_copy": 0,
            "worker_retained": 0,
            "worker_rejected": 0,
            "duplicate_read": 0,
            "retained_hit": 0,
            "retained_release": 0,
            "retained_occupancy": 0,
        }
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # requests skipped in waiting flow due async deps or constraints.
        self.skipped_waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )

        speculative_config = vllm_config.speculative_config
        self.use_eagle = False
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.num_lookahead_tokens = 0
        self.dynamic_sd_lookup: list[int] | None = None
        if speculative_config is not None:
            if speculative_config.num_speculative_tokens_per_batch_size:
                self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                    vllm_num_speculative_tokens=self.num_spec_tokens,
                )
            if speculative_config.use_eagle():
                self.use_eagle = True
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.uses_draft_model():
                self.num_lookahead_tokens = self.num_spec_tokens
            if speculative_config.use_dflash() or speculative_config.use_dspark():
                # DFlash (sample_from_anchor=False) requires an extra lookahead slot
                # for the bonus token query plus each draft token. Anchor-first
                # DSpark (sample_from_anchor=True) only queries num_spec_tokens.
                self.num_lookahead_tokens = self.num_spec_tokens + (
                    0 if speculative_config.sample_from_anchor else 1
                )

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        unified_kv_config = get_unified_kv_config()
        self._ukv_trace = (
            ukv_req_trace.UnifiedKVRequestTrace()
            if ukv_req_trace.ENABLED and unified_kv_config.role == "producer"
            else None
        )
        self._ukv_ctrl = (
            ctrl_channel.ControlReceiver(ctrl_channel.channel_address(vllm_config))
            if ctrl_channel.ENABLED
            and unified_kv_config.role == "producer"
            and self.connector is not None
            else None
        )
        self._ukv_cmd = (
            ctrl_channel.CommandPublisher(ctrl_channel.cmd_channel_address(vllm_config))
            if ctrl_channel.cmd_channel_enabled()
            and unified_kv_config.role == "producer"
            and self.connector is not None
            else None
        )
        self._ukv_load_ranks = {} if self._ukv_ctrl is not None else None
        self._ukv_load_invalid_blocks = {} if self._ukv_ctrl is not None else None
        self.unified_kv_require_handoff = unified_kv_config.require_handoff
        self.unified_kv_archive_enabled = unified_kv_config.archive_transport_enabled
        self.unified_kv_store_export_at_handoff = (
            unified_kv_config.store_export_at_handoff
            and unified_kv_config.role == "producer"
        )
        self.unified_kv_replacement_enabled = unified_kv_config.replacement_enabled
        self.unified_kv_token_buffer = unified_kv_config.token_buffer_enabled
        self._drain_before_schedule = drain_before_schedule_enabled(unified_kv_config)
        self._fit_chunks_to_kv = fit_chunks_to_kv_enabled(unified_kv_config)
        self._preempt_resubmit = preempt_resubmit_enabled(unified_kv_config)
        self._debug_preempt_every = (
            unified_kv_config.debug_preempt_every if self._preempt_resubmit else 0
        )
        self._load_lookahead_steps = load_lookahead_steps(unified_kv_config)
        self._load_lookahead_past_compute = (
            self._load_lookahead_steps > 0
            and unified_kv_config.load_lookahead_past_compute
        )
        self._load_lookahead_min_free_blocks = (
            unified_kv_config.load_lookahead_min_free_blocks
        )
        self._import_max_reserve_blocks = int(
            os.environ.get("UNIFIED_KV_IMPORT_MAX_RESERVE_BLOCKS", "8192")
        )
        is_kv_producer = (
            bool(kv_transfer_config is not None and kv_transfer_config.is_kv_producer)
            or unified_kv_config.role == "producer"
        )
        self._producer_sjf = (
            is_kv_producer
            and self.policy == SchedulingPolicy.FCFS
            and os.environ.get("UNIFIED_KV_PRODUCER_SJF", "0") == "1"
        )
        self._producer_sjf_running = (
            self._producer_sjf
            and os.environ.get("UNIFIED_KV_PRODUCER_SJF_RUNNING", "1") == "1"
        )
        self._producer_sjf_aging_tok_s = float(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S", "4096.0")
        )
        self._producer_sjf_running_aging_tok_s = float(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S", "0.0")
        )
        self._producer_sjf_starve_after_s = float(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S", "0.0")
        )
        self._producer_sjf_starve_aging_tok_s = float(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_STARVE_AGING_TOK_S", "4096.0")
        )
        self._producer_sjf_max_kv_usage = float(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE", "0.0")
        )
        self._producer_sjf_max_cold_running = int(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_MAX_COLD_RUNNING", "0")
        )
        self._producer_sjf_cold_threshold = int(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_COLD_THRESHOLD_TOKENS", "16384")
        )
        self._producer_sjf_cold_progress_every = int(
            os.environ.get("UNIFIED_KV_PRODUCER_SJF_COLD_PROGRESS_EVERY", "0")
        )
        self._producer_sjf_cold_starved_steps = 0
        self._load_lookahead_sjf_ignore_cold = (
            os.environ.get("UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD", "0") == "1"
        )
        self._max_async_loads_per_step = int(
            os.environ.get("UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP", "0")
        )
        self._producer_sjf_stalled_prev_step = False
        self._post_dispatch_items = post_dispatch_items(unified_kv_config)
        kv_tc = self.vllm_config.kv_transfer_config
        is_consumer_only = bool(
            kv_tc is not None and kv_tc.is_kv_consumer and not kv_tc.is_kv_producer
        )
        self._max_new_reqs_per_decode_step = (
            int(os.environ.get("UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP", "0"))
            if is_consumer_only
            else 0
        )
        spec_uses_full_prompt = bool(
            speculative_config is not None
            and (
                speculative_config.method in ("ngram", "suffix", "custom_class")
                or speculative_config.use_ngram_gpu()
            )
        )
        self._can_trim_decode_prompt_ids = bool(
            is_consumer_only
            and os.environ.get("UNIFIED_KV_TRIM_DECODE_PROMPT_IDS", "0") == "1"
            and not vllm_config.use_v2_model_runner
            and not vllm_config.model_config.uses_mrope
            and getattr(vllm_config.model_config, "uses_xdrope_dim", 0) == 0
            and not getattr(vllm_config.model_config, "logits_processors", None)
            and not spec_uses_full_prompt
        )
        self._c4a_permute_keys = (
            "evict"
            if unified_kv_config.c4a_permute_keys == "auto"
            and unified_kv_config.store_export
            else (
                "swap"
                if unified_kv_config.c4a_permute_keys == "auto"
                else unified_kv_config.c4a_permute_keys
            )
        )
        # A producer's handoff and C4A permutation need the warm top-k of the
        # last prompt token, which the sparse indexer records for prefill rows
        # only; the worker takes a chunk this short for a decode row.
        self._max_decode_row_tokens = 0
        if (
            unified_kv_config.role == "producer"
            and unified_kv_config.uses_partial_warm_policy
        ):
            self._max_decode_row_tokens = 1
            if speculative_config is not None and self.num_spec_tokens:
                spec_rows = 2 if speculative_config.parallel_drafting else 1
                self._max_decode_row_tokens += spec_rows * self.num_spec_tokens
        # Number of schedule() calls so far.
        self._num_schedules = 0
        self._import_geometry = None
        self._standalone_c4a_permute = unified_kv_config.standalone_c4a_permute
        self._ukv_pf_install_seq = 0
        self._ukv_pf_install_ranks: dict[int, set[int]] = {}
        self._ukv_pf_install_world: dict[int, int] = {}
        self._leash_eager_reclaim = (
            os.environ.get("UNIFIED_KV_LEASH_EAGER_RECLAIM", "0") == "1"
        )
        self._leash_ledger: LeashLedger | None = None
        # FIFO of (ready, due, work): work may run once the batch of schedule()
        # call `ready` is dispatched and must run before call `due` starts.
        self._post_dispatch_queue: deque[tuple[int, int, Callable[[], None]]] = deque()
        # Promoted loaded requests whose keys are not registered yet:
        # request id -> (request, tokens to cache).
        self._pending_promotions: dict[str, tuple[Request, int]] = {}
        unified_kv_policy_map = (
            UnifiedKVPolicyMap.from_kv_cache_config(
                unified_kv_config,
                kv_cache_config,
            )
            if unified_kv_config.enabled
            else None
        )
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            scheduler_block_size=self.block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            watermark=self.scheduler_config.watermark,
            unified_kv_policy_map=unified_kv_policy_map,
        )
        # Bind GPU block pool to the KV connector. This must happen after
        # kv_cache_manager is constructed so block_pool is available.
        if self.connector is not None:
            self.connector.bind_gpu_block_pool(self.kv_cache_manager.block_pool)
        if unified_kv_config.role == "producer" and unified_kv_config.conserve_pool:
            pool_total = self.kv_cache_manager.block_pool.num_gpu_blocks
            mla_bs = 16
            idx_bs = 64
            for grp in self.kv_cache_config.kv_cache_groups:
                bs = grp.kv_cache_spec.block_size
                if bs == 64:
                    idx_bs = bs
                elif bs < 64:
                    mla_bs = bs
            res_ratio = (
                unified_kv_config.resident_page_ratio
                if unified_kv_config.resident_page_ratio > 0
                else 0.12
            )
            self._leash_ledger = LeashLedger.from_env(
                total_blocks=pool_total,
                base_token_budget=self.max_num_scheduled_tokens,
                mla_block_size=mla_bs,
                idx_block_size=idx_bs,
                resident_ratio=res_ratio,
            )
        self._c4a_permute_enabled = bool(
            getattr(self.connector, "unified_kv_c4a_permute_enabled", False)
        )
        self._early_peer_fetch_install = (
            self.connector.unified_kv_early_peer_fetch_install
            if self.connector is not None
            else "0"
        )

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        self.use_v1_pp_decode_cadence = vllm_config.use_v1_pp_decode_cadence
        # Scheduler iteration counter. Drives the V2+PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0
        # V1 PP decode cadence: request ids of the last pp_size steps. A request
        # scheduled pp_size steps ago gets its sampled token from the worker's
        # token ring, so it need not resend all of its token ids.
        self.recent_step_scheduled_req_ids: deque[set[str]] = deque(
            maxlen=self.parallel_config.pipeline_parallel_size
        )
        self.balance_pp_decode_phases = (
            self.use_v1_pp_decode_cadence and envs.VLLM_PP_DECODE_PHASE_BALANCE
        )
        # DP prefill balancing: Flag to track whether the last cadence-aligned
        # prefill batch fully drained the waiting queue. Prefill throttling
        # is disabled in this case.
        self.prefill_capacity_bound = False
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )

        # Counts of non-empty steps scheduled / processed. update_from_output
        # is called once per scheduled step in FIFO order, so these stay in sync.
        self.sched_step_seq = 0
        self.processed_step_seq = 0
        # FIFO of (fence_seq, blocks): blocks become safe to free once
        # processed_step_seq >= fence_seq.
        self.deferred_frees: deque[tuple[int, list[KVCacheBlock]]] = deque()

        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.enable_return_routed_experts = (
            vllm_config.model_config.enable_return_routed_experts
        )

        if self.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_mgr = RoutedExpertsManager(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
            )
            # Block-ID snapshot taken at schedule time (before forward),
            # so update_from_output can read slot data even if a later
            # schedule() frees the blocks (async scheduling race).
            self._re_block_ids: dict[str, list[int]] = {}

        self._pause_state: PauseState = PauseState.UNPAUSED

        # In-flight requests still prefilling (prefill chunks + in-progress
        # async KV loads). Their remaining-block reservation gates async loads.
        self._inflight_prefills: set[Request] = set()
        self._stalled_since: float | None = None

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        num_uncached_common_prefix_tokens: int = 0,
    ) -> int:
        num_computed_tokens = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Perform block-aligned splitting at prefill phase, including:
        # * non-resumed requests: num_computed_tokens < num_prompt_tokens + 0
        # * resumed requests: num_computed_tokens < (
        #                       num_prompt_tokens + num_output_tokens
        #                     )
        # NOTE: Use `request.num_tokens - 1` to bypass normal decoding.
        if num_computed_tokens < max(request.num_prompt_tokens, request.num_tokens - 1):
            # To enable block-aligned caching of the Mamba state, `num_new_tokens`
            # must be a multiple of `block_size`.
            # As an exception, if `num_new_tokens` is less than `block_size`, the
            # state is simply not cached, requiring no special handling.
            # Additionally, when Eagle mode is enabled, FullAttn prunes the last
            # matching block. To prevent this from causing a Mamba cache miss, the
            # last chunk must be not smaller than `block_size`.
            block_size = self.cache_config.block_size
            last_cache_position = request.num_tokens - request.num_tokens % block_size
            # eagle prune
            if self.use_eagle:
                last_cache_position = max(last_cache_position - block_size, 0)
            num_computed_tokens_after_sched = num_computed_tokens + num_new_tokens
            if num_computed_tokens_after_sched < last_cache_position:
                # align to block_size
                num_new_tokens = num_new_tokens // block_size * block_size
            elif (
                num_computed_tokens
                < last_cache_position
                < num_computed_tokens_after_sched
            ):
                # force to cache the last chunk
                num_new_tokens = last_cache_position - num_computed_tokens
            else:
                # prefill the last few tokens
                pass

            # Marconi cache admission optimization:
            # cache common prefixes by scheduling num_new_tokens = common prefix length
            if (
                num_uncached_common_prefix_tokens >= block_size
                and num_new_tokens > num_uncached_common_prefix_tokens
            ):
                num_new_tokens = num_uncached_common_prefix_tokens
                # keep alignment to block_size
                num_new_tokens = num_new_tokens // block_size * block_size
        return num_new_tokens

    def _finish_admission_error(
        self,
        request: Request,
        error: KVCacheRequestUnschedulableError,
        request_error_ids: list[str],
    ) -> None:
        logger.error("%s", error)
        request_id = request.request_id
        self._pending_request_errors[request_id] = request
        request_error_ids.append(request_id)
        self.finish_requests(request_id, RequestStatus.FINISHED_ERROR)

    def _has_unified_kv_partial_policy(self) -> bool:
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            policy = getattr(manager, "unified_kv_policy", None)
            if (
                policy is not None
                and policy.enabled
                and policy.transfer_mode == "partial"
                and policy.warm_policy != "all"
            ):
                return True
        return False

    def _requires_unified_kv_handoff(self, request: Request) -> bool:
        params = request.kv_transfer_params
        return bool(
            self.unified_kv_require_handoff
            and params is not None
            and params.get("do_remote_decode")
            and not is_unified_kv_import(params)
            and self._has_unified_kv_partial_policy()
        )

    def _ensure_import_geometry(self):
        if self._import_geometry is None:
            from vllm.v1.unified_kv.c4a_permutation import (
                build_producer_layer_geometry,
            )

            self._import_geometry = build_producer_layer_geometry(
                get_unified_kv_config(), self.kv_cache_config
            )
        return self._import_geometry

    def _reject_invalid_unified_kv_import(
        self, request: Request, request_error_ids: list[str]
    ) -> bool:
        """Fail an imported request whose source handoff does not match."""
        geometry = self._ensure_import_geometry()
        try:
            imported_warm_pages(
                request.kv_transfer_params,
                geometry,
                request.num_prompt_tokens,
            )
            bundled = self.kv_cache_manager.coordinator._bundled_managers()
            expected_pages = (
                (request.num_prompt_tokens + bundled[0].block_size - 1)
                // bundled[0].block_size
                if bundled
                else None
            )
            imported_c4a_bundle_frames(request.kv_transfer_params, expected_pages)
        except ValueError as exc:
            request_id = request.request_id
            logger.error("Unified KV import of %r rejected: %s", request_id, exc)
            self._pending_request_errors[request_id] = request
            request_error_ids.append(request_id)
            self.finish_requests(request_id, RequestStatus.FINISHED_ERROR)
            return True
        return False

    def _finish_missing_unified_kv_handoff(
        self,
        request: Request,
        request_error_ids: list[str],
    ) -> None:
        request_id = request.request_id
        logger.error(
            "Unified KV handoff is required for remote decode request %r, but "
            "kv_transfer_params has no handoff metadata; refusing to use "
            "PartialResidencyManager warm-page fallback.",
            request_id,
        )
        self._pending_request_errors[request_id] = request
        request_error_ids.append(request_id)
        self.finish_requests(request_id, RequestStatus.FINISHED_ERROR)

    def _holds_unified_kv_handoff(self, request: Request) -> bool:
        """Whether preempting ``request`` finishes it (UNIFIED_KV_PREEMPT_RESUBMIT)."""
        return (
            self._preempt_resubmit
            and get_unified_kv_request_handoff(request.kv_transfer_params) is not None
        )

    def _finish_preempted_unified_kv_request(
        self, request: Request, request_error_ids: list[str]
    ) -> None:
        """Finish a request holding a handoff in place of preempting it.

        Its warm pages, peer-fetch rows and producer pages belong to a handoff
        that cannot be replayed here; the finish path releases them on both
        sides. The client resubmits prompt + output tokens to the producer.
        The caller has taken the request out of ``self.running``.
        """
        logger.warning(
            "Finishing unified KV request %s instead of preempting it after %d "
            "output tokens (stop_reason %s).",
            request.request_id,
            request.num_output_tokens,
            PREEMPTED_STOP_REASON,
        )
        request.stop_reason = PREEMPTED_STOP_REASON
        self._pending_request_errors[request.request_id] = request
        request_error_ids.append(request.request_id)
        self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    def _num_free_blocks_all_pools(self) -> int:
        block_pool = self.kv_cache_manager.block_pool
        return block_pool.get_num_free_blocks() + sum(
            namespace.get_num_free_blocks()
            for namespace in block_pool.namespace_pools.values()
        )

    def _debug_preempt_one(self, request_error_ids: list[str]) -> None:
        """UNIFIED_KV_DEBUG_PREEMPT_EVERY: finish the newest decoding request
        that holds a handoff as preempted."""
        for request in reversed(self.running):
            if (
                request.num_output_tokens >= 16
                and not request.is_prefill_chunk
                and self._holds_unified_kv_handoff(request)
            ):
                self.running.remove(request)
                self._finish_preempted_unified_kv_request(request, request_error_ids)
                return

    def _peek_prefetched_ext_hit_tokens(self, req_id: str) -> int:
        connector = self.connector
        if connector is None:
            return 0
        connectors = getattr(connector, "_connectors", None) or (connector,)
        best = 0
        for sub in connectors:
            sched = getattr(sub, "connector_scheduler", None)
            client = getattr(sched, "client", None)
            kept = getattr(client, "kept", None)
            if not kept:
                continue
            entry = kept.get(req_id)
            if entry is None:
                continue
            val = entry.result
            if val is None and entry.future.done():
                try:
                    val = entry.future.result()
                except Exception:
                    val = 0
            if val and val > best:
                best = int(val)
        return best

    def _producer_sjf_rem_and_eff(
        self,
        request: Request,
        now_wall: float,
        *,
        is_running: bool = False,
    ) -> tuple[int, float, int]:
        computed = request.num_computed_tokens
        l1_computed = computed
        if (
            computed == 0
            and self.kv_cache_manager.enable_caching
            and not self.kv_cache_manager.skip_gpu_prefix_hits
            and not request.skip_reading_prefix_cache
            and getattr(request, "block_hashes", None)
        ):
            l1_computed = (
                self.kv_cache_manager.coordinator.find_longest_cache_hit_length(
                    request.block_hashes, max(0, request.num_tokens - 1)
                )
            )
            computed = l1_computed
            ext_hit = self._peek_prefetched_ext_hit_tokens(request.request_id)
            if ext_hit > computed:
                computed = ext_hit
        req_tot = max(request.num_prompt_tokens, request.num_tokens)
        rem = max(0, req_tot - computed)
        alloc_tokens = rem if (is_running or request.num_computed_tokens > 0) else max(
            0, req_tot - l1_computed
        )
        aging = (
            self._producer_sjf_running_aging_tok_s
            if is_running
            else self._producer_sjf_aging_tok_s
        )
        age = max(0.0, now_wall - request.arrival_time)
        starve_bonus = (
            self._producer_sjf_starve_aging_tok_s
            * max(0.0, age - self._producer_sjf_starve_after_s)
            if self._producer_sjf_starve_after_s > 0.0
            else 0.0
        )
        eff = float(rem) - aging * age - starve_bonus
        return rem, eff, alloc_tokens

    def _compute_sjf_reserve(
        self,
        running_eff: float,
        wait_entries: list[tuple[float, int, bool]],
        token_budget: int,
    ) -> int:
        promoted_need = 0
        unpromoted_need = 0
        for w_eff, w_rem, is_promoted in wait_entries:
            if w_eff >= running_eff:
                break
            if is_promoted:
                promoted_need += w_rem
                if promoted_need >= token_budget:
                    return token_budget
            else:
                unpromoted_need += w_rem
        if promoted_need == 0 and unpromoted_need == 0:
            return 0
        min_run_keep = min(token_budget, max(self.block_size, 1024))
        capped_unprom = min(unpromoted_need, max(0, token_budget - min_run_keep))
        return min(token_budget, promoted_need + capped_unprom)

    def _prepare_producer_sjf(
        self, token_budget: int, defer_prefills: bool
    ) -> tuple[list[tuple[float, int, bool]], dict[str, tuple[int, float, int]]]:
        now_wall = time.time()
        blocked: list[Request] = []
        ready: list[Request] = []
        for req in itertools.chain(self.skipped_waiting, self.waiting):
            if self._is_blocked_waiting_status(
                req.status
            ) and not self._try_promote_blocked_waiting_request(req):
                blocked.append(req)
            else:
                ready.append(req)

        key_cache: dict[str, tuple[int, float, int]] = {}
        for req in self.running:
            key_cache[req.request_id] = self._producer_sjf_rem_and_eff(
                req, now_wall, is_running=True
            )
        for req in ready:
            key_cache[req.request_id] = self._producer_sjf_rem_and_eff(
                req, now_wall, is_running=False
            )
        if len(ready) > 1:
            ready.sort(key=lambda r: (key_cache[r.request_id][1], r.arrival_time))
        while self.skipped_waiting:
            self.skipped_waiting.pop_request()
        for req in blocked:
            self.skipped_waiting.add_request(req)
        while self.waiting:
            self.waiting.pop_request()
        for req in ready:
            self.waiting.add_request(req)

        if not self._producer_sjf_running:
            return [], key_cache
        if len(self.running) > 1:
            self.running.sort(
                key=lambda r: (key_cache[r.request_id][1], r.arrival_time)
            )
        if self._producer_sjf_stalled_prev_step:
            self._producer_sjf_stalled_prev_step = False
            return [], key_cache
        if (
            self._producer_sjf_cold_progress_every > 0
            and self._producer_sjf_cold_starved_steps
            >= self._producer_sjf_cold_progress_every - 1
            and any(
                key_cache[r.request_id][0] > self._producer_sjf_cold_threshold
                for r in self.running
            )
        ):
            self._producer_sjf_cold_starved_steps = 0
            return [], key_cache
        if (
            self._producer_sjf_max_kv_usage > 0.0
            and self.kv_cache_manager.usage >= self._producer_sjf_max_kv_usage
        ):
            return [], key_cache
        if (
            not self.running
            or not ready
            or defer_prefills
            or token_budget <= 0
            or len(self.running) >= self.max_num_running_reqs
        ):
            return [], key_cache

        max_run_eff = max(key_cache[r.request_id][1] for r in self.running)
        free_slots = self.max_num_running_reqs - len(self.running)
        free_blocks = self._num_free_blocks_all_pools()
        wait_entries: list[tuple[float, int, bool]] = []
        promoted_total = 0
        cum_alloc_blocks = 0
        admitted = 0
        for req in ready:
            if admitted >= free_slots:
                break
            rem, eff, req_alloc = key_cache[req.request_id]
            if eff >= max_run_eff or rem <= 0:
                continue
            req_tot = max(req.num_prompt_tokens, req.num_tokens)
            # Promoted when remote KV load already finished, or when all cached
            # tokens are already resident in local GPU L1 (no async L3 load).
            is_promoted = req.num_computed_tokens > 0 or (
                req_alloc == rem and req_alloc < req_tot
            )
            req_blocks = (
                max(min(rem, token_budget), req_alloc) + self.block_size - 1
            ) // self.block_size
            if free_blocks < cum_alloc_blocks + req_blocks + 256:
                if not wait_entries:
                    break
                continue
            admitted += 1
            cum_alloc_blocks += req_blocks
            wait_entries.append((eff, rem, is_promoted))
            if is_promoted:
                promoted_total += rem
                if promoted_total >= token_budget:
                    break

        return wait_entries, key_cache

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        self._num_schedules += 1
        self._run_due_post_dispatch_work()
        if self._drain_unified_kv_ctrl():
            # Freed now, so this schedule() can already use the blocks.
            self._apply_unified_kv_warm_releases()

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []
        request_error_ids: list[str] = list(
            getattr(self, "_oob_load_error_ids", None) or ()
        )
        if getattr(self, "_oob_load_error_ids", None):
            self._oob_load_error_ids.clear()

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._leash_ledger is not None:
            token_budget = min(token_budget, self._leash_ledger.effective_token_budget)
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()
        if self.unified_kv_archive_enabled and self.connector is not None:
            defer_restores = "restore_keys" in self._post_dispatch_items
            restores: list[tuple[Request, tuple[int, ...]]] = []
            if defer_restores:
                self.kv_cache_manager.deferred_key_restores = restores
            try:
                self.connector.advance_unified_kv_archives(
                    self.kv_cache_manager,
                    self.requests,
                    self._inflight_prefill_reserved_blocks(),
                )
            finally:
                self.kv_cache_manager.deferred_key_restores = None
            # Exporters pin in this step: a restored request keeps its blocks
            # only until the consumer's terminal notification lands.
            finalized = self.connector.take_unified_kv_finalized_prefixes()
            if defer_restores:
                if restores or finalized:
                    self._defer_to_post_dispatch(
                        partial(self._finish_archive_restores, restores, finalized)
                    )
            else:
                for prefix in finalized:
                    self.connector.on_unified_kv_finalized(prefix)

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        if self.balance_pp_decode_phases:
            self._balance_pp_decode_phases()
        engine_step_trace.mark("s.pre")

        # Prefill chunks cut to the free blocks (UNIFIED_KV_FIT_CHUNKS_TO_KV).
        ukv_fit_running = ukv_fit_waiting = 0
        if (
            self._debug_preempt_every
            and self._num_schedules % self._debug_preempt_every == 0
        ):
            self._debug_preempt_one(request_error_ids)
        # Requests holding a handoff that preemption finished in this step.
        num_preempt_finished = 0
        sjf_wait_entries: list[tuple[float, int, bool]] = []
        sjf_keys: dict[str, tuple[int, float, int]] = {}
        if self._producer_sjf and self._pause_state == PauseState.UNPAUSED:
            sjf_wait_entries, sjf_keys = self._prepare_producer_sjf(
                token_budget, defer_prefills
            )

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # V2+PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            avail_budget = token_budget
            if sjf_wait_entries:
                r_eff = sjf_keys.get(request.request_id, (0, -math.inf, 0))[1]
                req_reserve = self._compute_sjf_reserve(
                    r_eff, sjf_wait_entries, token_budget
                )
                if req_reserve > 0:
                    avail_budget = max(0, token_budget - req_reserve)
            num_new_tokens = min(num_new_tokens, avail_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = max(
                0,
                min(
                    num_new_tokens,
                    self.max_model_len
                    - request.num_computed_tokens
                    - self.num_sampled_tokens_per_step,
                ),
            )
            if self._max_decode_row_tokens:
                num_new_tokens = self._cap_before_short_final_chunk(
                    request, request.num_computed_tokens, num_new_tokens
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            permanent_allocation_error = False
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    try:
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            num_new_tokens,
                            num_lookahead_tokens=self.num_lookahead_tokens,
                            raise_on_permanent_failure=True,
                        )
                    except KVCacheRequestUnschedulableError as error:
                        self._finish_admission_error(
                            request,
                            error,
                            request_error_ids,
                        )
                        new_blocks = None
                        permanent_allocation_error = True
                        break

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    if (
                        self._fit_chunks_to_kv
                        and request.is_prefill_chunk
                        and num_new_tokens > _FIT_CHUNK_MIN_TOKENS
                    ):
                        fit = self._fit_chunk_tokens(
                            request,
                            num_new_tokens,
                            self.kv_cache_manager.empty_kv_cache_blocks,
                            0,
                            0,
                            self.num_lookahead_tokens,
                        )
                        if fit:
                            new_blocks = self.kv_cache_manager.allocate_slots(
                                request,
                                fit,
                                num_lookahead_tokens=self.num_lookahead_tokens,
                            )
                            if new_blocks is not None:
                                num_new_tokens = fit
                                ukv_fit_running += 1
                                break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    if self._holds_unified_kv_handoff(preempted_req):
                        free_before = self._num_free_blocks_all_pools()
                        self._finish_preempted_unified_kv_request(
                            preempted_req, request_error_ids
                        )
                        num_preempt_finished += 1
                        if (
                            preempted_req == request
                            or self._num_free_blocks_all_pools() <= free_before
                        ):
                            # Its blocks come back once its in-flight steps
                            # (and write-backs) retire; finishing more requests
                            # would not help this allocation now.
                            break
                        continue
                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if permanent_allocation_error:
                # The request was removed from the running queue. Continue at
                # the same index, which now identifies the next request.
                continue
            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
                encoder_compute_budget = new_encoder_compute_budget
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)

        if self._producer_sjf and self._producer_sjf_cold_progress_every > 0:
            cold_running = [
                r
                for r in self.running
                if r.request_id in sjf_keys
                and sjf_keys[r.request_id][0] > self._producer_sjf_cold_threshold
            ]
            if cold_running:
                cold_toks = sum(
                    num_scheduled_tokens.get(r.request_id, 0) for r in cold_running
                )
                min_progress = max(self.block_size, self.max_num_scheduled_tokens // 2)
                if cold_toks >= min_progress:
                    self._producer_sjf_cold_starved_steps = 0
                else:
                    self._producer_sjf_cold_starved_steps += 1
            else:
                self._producer_sjf_cold_starved_steps = 0

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras
        engine_step_trace.mark("s.running")

        # Next, schedule the WAITING requests.
        if (
            not preempted_reqs
            and not num_preempt_finished
            and self._pause_state == PauseState.UNPAUSED
        ):
            step_skipped_waiting = create_request_queue(self.policy)
            # Once the budget is spent, only async loads are admitted, up to
            # these tokens (UNIFIED_KV_LOAD_LOOKAHEAD_STEPS).
            lookahead_tokens: int | None = None
            ukv_stop = "drained"
            ukv_loads = 0
            ukv_fails: dict[str, dict[str, Any]] = {}

            # Always admit zero-token OOB ``ukv_import`` requests first so they
            # never stall behind compute-bound prefills or lookahead watermarks.
            if self.connector is not None and (self.waiting or self.skipped_waiting):
                self._admit_waiting_imports(request_error_ids)

            while self.waiting or self.skipped_waiting:
                if len(self.running) == self.max_num_running_reqs:
                    ukv_stop = "max_running"
                    break

                request_queue = self._select_waiting_queue_for_scheduling()
                assert request_queue is not None

                request = request_queue.peek_request()
                request_id = request.request_id

                prefetch_only = token_budget <= 0
                if prefetch_only:
                    if (
                        self._max_async_loads_per_step > 0
                        and ukv_loads >= self._max_async_loads_per_step
                    ):
                        ukv_stop = "max_loads"
                        break
                    if lookahead_tokens is None:
                        lookahead_tokens = self._load_lookahead_tokens(
                            num_scheduled_tokens, step_skipped_waiting
                        )
                    if (
                        lookahead_tokens <= 0
                        and not is_unified_kv_import(request.kv_transfer_params)
                    ):
                        ukv_stop = "lookahead"
                        break

                if getattr(request, "_ukv_handoff_applied", False):
                    if self._is_blocked_waiting_status(
                        request.status
                    ) and not self._try_promote_blocked_waiting_request(request):
                        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                            logger.debug(
                                "%s is still in WAITING_FOR_REMOTE_KVS state.",
                                request_id,
                            )
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                else:
                    handoff = get_unified_kv_request_handoff(
                        request.kv_transfer_params,
                        request_id=request_id,
                    )
                    if self._requires_unified_kv_handoff(request) and handoff is None:
                        self._finish_missing_unified_kv_handoff(
                            request,
                            request_error_ids,
                        )
                        continue
                    if handoff is not None:
                        self.kv_cache_manager.apply_unified_kv_handoff(handoff)
                        request._ukv_handoff_applied = True

                    # try to promote blocked statuses while traversing skipped queue.
                    if self._is_blocked_waiting_status(
                        request.status
                    ) and not self._try_promote_blocked_waiting_request(request):
                        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                            logger.debug(
                                "%s is still in WAITING_FOR_REMOTE_KVS state.",
                                request_id,
                            )
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                if (
                    self.use_v1_pp_decode_cadence
                    and request.status == RequestStatus.PREEMPTED
                    and request.num_output_placeholders > 0
                ):
                    # Its last decode is still in flight; resume once that
                    # token lands so the replayed token ids include it.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                if prefetch_only and request.num_computed_tokens > 0:
                    # Loaded or resumed: it needs compute, which waits for
                    # budget. Keep looking for loads behind it.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                if (
                    prefetch_only
                    and self._producer_sjf
                    and self._load_lookahead_sjf_ignore_cold
                    and request.num_computed_tokens == 0
                    and request_id in sjf_keys
                ):
                    rem_est, _, req_alloc = sjf_keys[request_id]
                    if (
                        rem_est > self._producer_sjf_cold_threshold
                        or (req_alloc - rem_est) < 512
                    ):
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue

                if (
                    self._max_new_reqs_per_decode_step > 0
                    and scheduled_running_reqs
                    and len(scheduled_new_reqs) + len(scheduled_resumed_reqs)
                    >= self._max_new_reqs_per_decode_step
                    and request.num_computed_tokens > 0
                ):
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                if (
                    not prefetch_only
                    and self._producer_sjf
                    and self._producer_sjf_max_cold_running > 0
                    and request.num_computed_tokens == 0
                ):
                    rem_est = sjf_keys.get(request_id, (request.num_tokens, 0.0, 0))[0]
                    if rem_est > self._producer_sjf_cold_threshold:
                        cold_in_run = sum(
                            1
                            for r in self.running
                            if (r.num_tokens - r.num_computed_tokens)
                            > self._producer_sjf_cold_threshold
                        )
                        if cold_in_run >= self._producer_sjf_max_cold_running:
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                num_uncached_common_prefix_tokens = 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    if is_unified_kv_import(request.kv_transfer_params):
                        if self._reject_invalid_unified_kv_import(
                            request, request_error_ids
                        ):
                            continue
                        if (
                            self._leash_ledger is not None
                            and not self._leash_ledger.can_admit_lent(
                                request_id, request.num_prompt_tokens
                            )
                        ):
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue
                        new_computed_blocks = (
                            self.kv_cache_manager.empty_kv_cache_blocks
                        )
                        num_new_local_computed_tokens = 0
                    elif (
                        self._leash_ledger is not None
                        and not (
                            self._leash_ledger.can_admit_local(
                                request_id, request.num_prompt_tokens
                            )
                            and self._leash_ledger.can_admit_lent(
                                request_id, request.num_prompt_tokens
                            )
                        )
                    ):
                        if self._leash_ledger.redirect_on_reject:
                            self._leash_ledger.record_redirect()
                            request_queue.pop_request()
                            request.stop_reason = LEASH_REDIRECT_STOP_REASON
                            request.kv_transfer_params = None
                            self._pending_request_errors[request_id] = request
                            request_error_ids.append(request_id)
                            self.finish_requests(
                                request_id, RequestStatus.FINISHED_STOPPED
                            )
                            continue
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    # Get locally-cached tokens.
                    elif (
                        self.connector is not None
                        and self.has_mamba_layers
                        and isinstance(
                            self.kv_cache_manager.coordinator,
                            HybridKVCacheCoordinator,
                        )
                    ):
                        computed, per_group_hits = (
                            self.kv_cache_manager.coordinator.find_longest_cache_hit_per_group(
                                request.block_hashes,
                                request.num_tokens - 1,
                            )
                        )
                        new_computed_blocks = (
                            self.kv_cache_manager.create_kv_cache_blocks(computed)
                        )
                        # NOTE(ZhanqiuHu): For Mamba hybrid models,
                        # num_new_local_computed_tokens should be the FA hit
                        # length. This value is passed to the connector's
                        # get_num_new_matched_tokens which computes:
                        # external = total - local_computed.
                        # Using the FA hit skips re-transferring FA blocks
                        # already cached on D-side. The Mamba state (always
                        # the last block) is transferred unconditionally by
                        # _apply_prefix_caching in nixl/worker.py.
                        num_new_local_computed_tokens = max(per_group_hits)
                        if self.kv_cache_manager.log_stats:
                            assert self.kv_cache_manager.prefix_cache_stats is not None
                            self.kv_cache_manager.prefix_cache_stats.record(
                                num_tokens=request.num_tokens,
                                num_hits=num_new_local_computed_tokens,
                                preempted=request.num_preemptions > 0,
                            )
                    else:
                        max_hit = None
                        if (
                            self._max_decode_row_tokens
                            and request.kv_transfer_params
                            and request.kv_transfer_params.get("do_remote_decode")
                        ):
                            max_hit = (
                                request.num_prompt_tokens
                                - self._max_decode_row_tokens
                                - 1
                            )
                        new_computed_blocks, num_new_local_computed_tokens = (
                            self.kv_cache_manager.get_computed_blocks(request, max_hit)
                        )

                    # In case of hybrid models, obtain hint for Marconi-style APC logic
                    if self.has_mamba_layers:
                        num_uncached_common_prefix_tokens = getattr(
                            self.kv_cache_manager.coordinator,
                            "num_uncached_common_prefix_tokens",
                            0,
                        )

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue

                        num_external_computed_tokens = ext_tokens
                        if _HIT_PROBE:
                            self._log_hit_probe(
                                request,
                                num_new_local_computed_tokens,
                                num_external_computed_tokens,
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens

                    # Skip request with pending mm encoding prefetches
                    if (
                        self.ec_connector is not None
                        and request.mm_features
                        and not self.ec_connector.ensure_cache_available(
                            request, num_computed_tokens
                        )
                    ):
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                if prefetch_only and not load_kv_async:
                    if self._load_lookahead_past_compute:
                        # It keeps its place for compute; prefetch past it.
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    # A new prompt to compute keeps its place ahead of loads.
                    ukv_stop = "hol_compute"
                    break
                if load_kv_async:
                    if (
                        self._max_async_loads_per_step > 0
                        and ukv_loads >= self._max_async_loads_per_step
                    ):
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    ukv_stop = "defer"
                    break
                else:
                    if (
                        self._max_new_reqs_per_decode_step > 0
                        and scheduled_running_reqs
                        and len(scheduled_new_reqs) + len(scheduled_resumed_reqs)
                        >= self._max_new_reqs_per_decode_step
                    ):
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and num_new_tokens == 1
                        and (scheduled_running_reqs and not prefill_scheduled)
                    ):
                        num_new_tokens = 1 + self.num_spec_tokens
                        if (
                            num_new_tokens > token_budget
                            or num_computed_tokens + num_new_tokens > self.max_model_len
                        ):
                            # Prefer to not schedule than schedule un-padded here.
                            break
                        pad_spec_decode = True

                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0
                    if self._max_decode_row_tokens:
                        num_new_tokens = self._cap_before_short_final_chunk(
                            request, num_computed_tokens, num_new_tokens
                        )
                        if num_new_tokens == 0:
                            break

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                # Skip block alignment when setting up async receive (no local work).
                if self.need_mamba_block_aligned_split and not load_kv_async:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_uncached_common_prefix_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                limit_lookahead_tokens = load_kv_async and (
                    self.use_eagle or is_unified_kv_import(request.kv_transfer_params)
                )
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                is_ukv_imp = is_unified_kv_import(request.kv_transfer_params)
                reserved_blocks: int | dict[int | None, int] = 0
                if load_kv_async:
                    if is_ukv_imp:
                        reserved_blocks = self._import_reserved_blocks()
                    else:
                        # An async load holds its blocks for the whole transfer with
                        # no forward progress and isn't preemptible here. Admit it
                        # only if it fits in (free - other in-flight reservations), to
                        # avoid deadlock and predictable preemptions.
                        reserved_blocks = self._inflight_prefill_reserved_blocks()
                        if prefetch_only:
                            reserved_blocks = self._with_load_lookahead_watermark(
                                reserved_blocks
                            )

                try:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        delay_cache_blocks=load_kv_async,
                        num_encoder_tokens=num_encoder_tokens,
                        full_sequence_must_fit=self.scheduler_reserve_full_isl,
                        reserved_blocks=reserved_blocks,
                        has_scheduled_reqs=False if is_ukv_imp else bool(self.running),
                        raise_on_permanent_failure=True,
                    )
                except KVCacheRequestUnschedulableError as error:
                    self._finish_admission_error(
                        request,
                        error,
                        request_error_ids,
                    )
                    continue

                if (
                    new_blocks is None
                    and self._fit_chunks_to_kv
                    and not load_kv_async
                    and self.scheduler_config.enable_chunked_prefill
                    and num_new_tokens > _FIT_CHUNK_MIN_TOKENS
                ):
                    fit = self._fit_chunk_tokens(
                        request,
                        num_new_tokens,
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        effective_lookahead_tokens,
                    )
                    if fit:
                        # The full-sequence check would charge a whole budget
                        # of window slots; the cut chunk is what is held now.
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            fit,
                            num_new_computed_tokens=num_new_local_computed_tokens,
                            new_computed_blocks=new_computed_blocks,
                            num_lookahead_tokens=effective_lookahead_tokens,
                            num_external_computed_tokens=num_external_computed_tokens,
                            num_encoder_tokens=num_encoder_tokens,
                            reserved_blocks=reserved_blocks,
                            has_scheduled_reqs=bool(self.running),
                        )
                        if new_blocks is not None:
                            num_new_tokens = fit
                            ukv_fit_waiting += 1

                if new_blocks is None:
                    # The request cannot be scheduled.
                    if _ALLOC_TRACE:
                        logger.info_once(
                            "Unified KV waiting admission blocked by KV block capacity"
                        )
                    if self._ukv_trace is not None:
                        kind = (
                            "loaded"
                            if request.num_computed_tokens > 0
                            else "load"
                            if load_kv_async
                            else "compute"
                        )
                        if kind not in ukv_fails:
                            ukv_fails[kind] = self._ukv_alloc_failure(
                                request,
                                num_new_tokens,
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                num_external_computed_tokens,
                                effective_lookahead_tokens,
                                reserved_blocks,
                            )

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    if request.num_computed_tokens > 0:
                        # It already holds the KV of its loaded prefix. Stopping
                        # here would also strand the loaded requests queued
                        # behind it, whose blocks nothing else can reclaim.
                        request_queue.pop_request()
                        step_skipped_waiting.prepend_request(request)
                        continue
                    ukv_stop = "kv_alloc_load" if load_kv_async else "kv_alloc"
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                    ):
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                request = request_queue.pop_request()
                if self._leash_ledger is not None:
                    if is_unified_kv_import(request.kv_transfer_params):
                        self._leash_ledger.try_admit_lent(
                            request_id, request.num_prompt_tokens
                        )
                    else:
                        self._leash_ledger.try_admit_local(
                            request_id, request.num_prompt_tokens
                        )
                if self._ukv_trace is not None and request.num_computed_tokens == 0:
                    self._ukv_trace.mark(
                        request,
                        "load_admit" if load_kv_async else "compute_admit",
                        local=num_new_local_computed_tokens,
                        ext=num_external_computed_tokens,
                        prefetch_only=prefetch_only,
                    )
                if load_kv_async:
                    ukv_loads += 1
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    step_skipped_waiting.prepend_request(request)
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    self._inflight_prefills.add(request)
                    if prefetch_only and lookahead_tokens is not None:
                        lookahead_tokens -= max(
                            request.num_tokens - num_computed_tokens, 1
                        )
                    continue

                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                if pad_spec_decode:
                    scheduled_spec_decode_tokens[request_id] = [
                        -1
                    ] * self.num_spec_tokens
                # Only track requests that will still be prefilling after this chunk.
                if num_computed_tokens + num_new_tokens < request.num_tokens:
                    self._inflight_prefills.add(request)
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
                # Allocate for external load encoder cache
                if external_load_encoder_input:
                    for i in external_load_encoder_input:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_waiting:
                self.skipped_waiting.prepend_requests(step_skipped_waiting)
            if self._ukv_trace is not None:
                self._ukv_trace.log(
                    "ukvsched",
                    budget_left=token_budget,
                    loads=ukv_loads,
                    lookahead=lookahead_tokens,
                    stop=ukv_stop,
                    waiting=len(self.waiting) + len(self.skipped_waiting),
                    running=len(self.running),
                    free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                    **({"fails": ukv_fails} if ukv_fails else {}),
                    **(
                        {"fit": [ukv_fit_running, ukv_fit_waiting]}
                        if ukv_fit_running or ukv_fit_waiting
                        else {}
                    ),
                )
                self._ukv_census_calls += 1
                if (
                    ukv_req_trace.CENSUS_EVERY > 0
                    and self._ukv_census_calls % ukv_req_trace.CENSUS_EVERY == 0
                ):
                    self._ukv_trace.log("ukvkv", **self._ukv_kv_census())

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                self.prefill_capacity_bound = bool(self.waiting)

        if not num_scheduled_tokens and not self.running:
            evicted = self._maybe_evict_stalled_loaded_request(request_error_ids)
            if evicted is not None:
                preempted_reqs.append(evicted)
        else:
            self._stalled_since = None
        engine_step_trace.mark("s.waiting")

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request_id = self.running[0].request_id
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(any_request_id)
                )

        tokbuf_block_ids: dict[str, list[int]] | None = None
        if self.unified_kv_token_buffer:
            tokbuf_block_ids = {}
            for req in itertools.chain(scheduled_new_reqs, scheduled_resumed_reqs):
                ids = self.kv_cache_manager.get_unified_kv_tokbuf_block_ids(
                    req.request_id
                )
                if ids is not None:
                    tokbuf_block_ids[req.request_id] = ids

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs.extend(scheduled_resumed_reqs)
            scheduled_resumed_reqs.clear()
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                self._make_new_request_data(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step (MRV1-only).
        if not self.use_v2_model_runner:
            self.prev_step_scheduled_req_ids.clear()
            self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())
            if self.use_v1_pp_decode_cadence:
                self.recent_step_scheduled_req_ids.append(set(num_scheduled_tokens))

        if self._ukv_trace is not None:
            for req_id, num_tokens in num_scheduled_tokens.items():
                if num_tokens > 0:
                    self._ukv_trace.compute(self.requests[req_id], num_tokens)

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if self.needs_kv_cache_zeroing
            else None
        )

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            request_error_ids=request_error_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            unified_kv_tokbuf_block_ids=tokbuf_block_ids,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.kv_cache_manager.checkpoint_step_write_enabled:
            self._offer_unified_kv_checkpoint_tails()
        if self.connector is not None:
            # A permutation spec names the early-installed rows it regroups.
            self._queue_unified_kv_early_installs(num_scheduled_tokens)
            self._queue_unified_kv_c4a_permutations(num_scheduled_tokens)
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta
            if self._ukv_cmd is not None:
                pop_loads = getattr(self.connector, "pop_pending_store_loads", None)
                loads = pop_loads() if pop_loads is not None else None
                if loads is not None:
                    self._ukv_cmd.publish(ctrl_channel.CMD_STORE_LOADS, loads)
                pop_imports = getattr(
                    self.connector, "pop_pending_oob_import_reads", None
                )
                oob_imports = pop_imports() if pop_imports is not None else None
                if oob_imports is not None:
                    self._ukv_cmd.publish(
                        ctrl_channel.CMD_NIXL_IMPORT_READS, oob_imports
                    )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        if sjf_wait_entries and total_num_scheduled_tokens == 0 and self.running:
            self._producer_sjf_stalled_prev_step = True

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _make_new_request_data(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> NewRequestData:
        if getattr(self, "_can_trim_decode_prompt_ids", False):
            prompt_ids = request.prompt_token_ids
            sp = request.sampling_params
            sp_extra = getattr(sp, "extra_args", None) if sp is not None else None
            has_non_kv_extra = bool(
                sp_extra and any(k != "kv_transfer_params" for k in sp_extra)
            )
            worker_sp = sp
            if sp is not None and sp_extra and "kv_transfer_params" in sp_extra:
                import copy

                worker_sp = copy.copy(sp)
                remaining = {
                    k: v for k, v in sp_extra.items() if k != "kv_transfer_params"
                }
                worker_sp.extra_args = remaining or None
            if (
                prompt_ids is not None
                and len(prompt_ids) > 1
                and request.num_computed_tokens >= len(prompt_ids) - 1
                and request.prompt_embeds is None
                and request.prompt_is_token_ids is None
                and not request.mm_features
                and request.pooling_params is None
                and (
                    sp is None
                    or (
                        sp.prompt_logprobs is None
                        and sp.repetition_penalty == 1.0
                        and sp.frequency_penalty == 0.0
                        and sp.presence_penalty == 0.0
                        and getattr(sp, "thinking_token_budget", None) is None
                        and not has_non_kv_extra
                        and not getattr(sp, "logits_processors", None)
                    )
                )
            ):
                offset = min(request.num_computed_tokens, len(prompt_ids) - 1)
                if offset > 0:
                    return NewRequestData.from_request(
                        request,
                        block_ids,
                        prompt_token_ids=prompt_ids[offset:],
                        prompt_token_ids_offset=offset,
                        sampling_params=worker_sp,
                    )
            if worker_sp is not sp:
                return NewRequestData.from_request(
                    request, block_ids, sampling_params=worker_sp
                )
        return NewRequestData.from_request(request, block_ids)

    def _record_unified_kv_admission_runtime(self, name: str, count: int = 1) -> None:
        self._unified_kv_admission_runtime[name] = (
            self._unified_kv_admission_runtime.get(name, 0) + count
        )

    def _record_unified_kv_admission_rejection(self, reason: str) -> None:
        if reason == "candidate_reconcile_reject":
            self._record_unified_kv_admission_runtime("candidate_generation_stale")
        else:
            self._record_unified_kv_admission_runtime("rejected_stale")
        self._record_unified_kv_admission_runtime(reason)

    def _merge_manager_reconcile_diagnostics(self, manager: object) -> None:
        diagnostics = getattr(manager, "admission_reconcile_rejections", {})
        if not isinstance(diagnostics, dict):
            return
        seen = self._unified_kv_reconcile_diag_seen.setdefault(id(manager), {})
        for reason, count in diagnostics.items():
            count = int(count)
            delta = count - seen.get(reason, 0)
            if delta > 0:
                self._record_unified_kv_admission_runtime(f"reconcile_{reason}", delta)
            seen[reason] = max(seen.get(reason, 0), count)

    def _merge_unified_kv_admission_stats(
        self, connector_stats: KVConnectorStats | None
    ) -> None:
        if connector_stats is None:
            return
        data = getattr(connector_stats, "data", None)
        if not isinstance(data, dict):
            return
        intervals = data.get("admission_intervals", ())
        if not isinstance(intervals, (list, tuple)):
            return
        for interval in intervals:
            if not isinstance(interval, dict):
                continue
            for name in (
                "candidate_total",
                "install_ack_total",
                "candidate_dedup",
                "install_ack_dedup",
                "worker_copy",
                "copy_bytes",
                "selection_duplicate_pages",
                "backend_duplicate_reads",
                "worker_retained",
                "worker_rejected",
                "duplicate_read",
                "retained_hit",
                "retained_release",
                "retained_occupancy",
                "retained_peak",
                "writeback_committed",
                "writeback_transient_fallbacks",
                "writeback_bounded_wait_count",
                "writeback_bounded_wait_time_ns",
            ):
                value = interval.get(name, 0)
                if isinstance(value, int) and not isinstance(value, bool):
                    if name == "retained_peak":
                        self._unified_kv_admission_runtime[name] = max(
                            self._unified_kv_admission_runtime.get(name, 0), value
                        )
                    elif name == "retained_occupancy":
                        self._unified_kv_admission_runtime[name] = value
                    else:
                        self._record_unified_kv_admission_runtime(name, value)
            # Point-in-time count, not an additive interval value.
            pending = interval.get("writeback_pending", 0)
            if isinstance(pending, int) and not isinstance(pending, bool):
                self._unified_kv_admission_runtime["writeback_pending"] = pending

    def get_unified_kv_admission_runtime(self) -> dict[str, int]:
        """Return a JSON-safe snapshot of Unified KV admission counters."""
        counters = self._unified_kv_admission_runtime
        rejected = int(
            counters.get("rejected_stale", 0) + counters.get("worker_rejected", 0)
        )
        runtime = {
            "staged_candidates": int(counters.get("candidate_total", 0)),
            "queued_commands": int(counters.get("queued_commands", 0)),
            "worker_copies": int(counters.get("worker_copy", 0)),
            "install_acks": int(counters.get("install_ack_total", 0)),
            "scheduler_commits": int(counters.get("scheduler_commits", 0)),
            "rejected_or_stale": rejected,
            "retained_current": int(counters.get("retained_occupancy", 0)),
            "retained_peak": int(counters.get("retained_peak", 0)),
            "copy_bytes": int(counters.get("copy_bytes", 0)),
            # Keep internal names for existing diagnostics/tests.
            "candidate_dedup": int(counters.get("candidate_dedup", 0)),
            "install_ack_dedup": int(counters.get("install_ack_dedup", 0)),
            "worker_copy": int(counters.get("worker_copy", 0)),
            "worker_retained": int(counters.get("worker_retained", 0)),
            "worker_rejected": int(counters.get("worker_rejected", 0)),
            "selection_duplicate_pages": int(
                counters.get("selection_duplicate_pages", 0)
            ),
            "backend_duplicate_reads": int(counters.get("backend_duplicate_reads", 0)),
            "duplicate_read": int(counters.get("duplicate_read", 0)),
            "retained_hit": int(counters.get("retained_hit", 0)),
            "retained_release": int(counters.get("retained_release", 0)),
            "duplicate_reads": int(counters.get("duplicate_read", 0)),
            "retained_hits": int(counters.get("retained_hit", 0)),
            "retained_releases": int(counters.get("retained_release", 0)),
            "retained_occupancy": int(counters.get("retained_occupancy", 0)),
            "rejected_stale": int(counters.get("rejected_stale", 0)),
            "stale_request": int(counters.get("stale_request", 0)),
            "stale_generation": int(counters.get("stale_generation", 0)),
            "candidate_generation_stale": int(
                counters.get("candidate_generation_stale", 0)
            ),
            "candidate_reconcile_reject": int(
                counters.get("candidate_reconcile_reject", 0)
            ),
            "candidate_no_install_target": int(
                counters.get("candidate_no_install_target", 0)
            ),
            "candidate_plan_exception": int(
                counters.get("candidate_plan_exception", 0)
            ),
            "install_validate_reject": int(counters.get("install_validate_reject", 0)),
            "install_commit_reject": int(counters.get("install_commit_reject", 0)),
            "writeback_committed": int(counters.get("writeback_committed", 0)),
            "writeback_pending": int(counters.get("writeback_pending", 0)),
            "writeback_transient_fallbacks": int(
                counters.get("writeback_transient_fallbacks", 0)
            ),
            "writeback_bounded_wait_count": int(
                counters.get("writeback_bounded_wait_count", 0)
            ),
            "writeback_bounded_wait_time_ns": int(
                counters.get("writeback_bounded_wait_time_ns", 0)
            ),
        }
        reconcile_reasons = (
            "invalid_result",
            "invalid_shape",
            "invalid_score",
            "missing_page",
            "page_not_remote",
            "missing_record",
            "cached_conflict",
            "transition_error",
            "version_epoch_mismatch",
        )
        for reason in reconcile_reasons:
            runtime[f"reconcile_{reason}"] = int(counters.get(f"reconcile_{reason}", 0))
        return runtime

    def queue_unified_kv_admission_commands(self, metadata: object | None) -> None:
        """Queue validated admission commands for the next worker step."""
        if self.connector is not None:
            self.connector.queue_unified_kv_admission_commands(metadata)

    def queue_unified_kv_admission_plan(
        self, plan: AdmissionPlan, layer_name: str
    ) -> bool:
        """Queue one already-validated free-target admission plan."""
        from vllm.v1.unified_kv.admission import (
            UnifiedKVAdmissionCommandMetadata,
            admission_command_from_plan,
        )

        command = admission_command_from_plan(plan, layer_name)
        if command is None or self.connector is None:
            return False
        queued_identities = getattr(self, "_queued_admission_command_identities", None)
        if queued_identities is None:
            queued_identities = self._queued_admission_command_identities = set()
        queued_targets = getattr(self, "_queued_admission_targets", None)
        if queued_targets is None:
            queued_targets = self._queued_admission_targets = set()
        if command.identity in queued_identities:
            return True
        self.queue_unified_kv_admission_commands(
            UnifiedKVAdmissionCommandMetadata(commands=(command,))
        )
        self._record_unified_kv_admission_runtime("queued_commands")
        queued_identities.add(command.identity)
        target_key = (command.namespace_id, command.target_block_id)
        queued_targets.add(target_key)
        self._queued_admission_target_by_identity[command.identity] = target_key
        return True

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _maybe_evict_stalled_loaded_request(
        self, request_error_ids: list[str]
    ) -> Request | None:
        """Free the KV of one waiting request whose external load is done.

        Async loads allocate their whole prefix up front and such requests are
        not running, so preemption never reclaims them. When they hold the KV
        that every waiting request needs, nothing runs and nothing frees it;
        after a stall of _STALL_EVICT_S this frees the largest holder, which
        looks its prefix up again when rescheduled. A holder of a unified KV
        handoff is finished instead (UNIFIED_KV_PREEMPT_RESUBMIT).
        """
        if _STALL_EVICT_S <= 0:
            return None
        candidates = [
            request
            for request in itertools.chain(self.skipped_waiting, self.waiting)
            if not is_unified_kv_import(request.kv_transfer_params)
            and (
                (
                    request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                    and request.num_computed_tokens > 0
                )
                or (
                    request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                    and request.request_id in self.finished_recving_kv_req_ids
                )
            )
        ]
        now = time.monotonic()
        if not candidates:
            self._stalled_since = None
            return None
        if self._stalled_since is None:
            self._stalled_since = now
            return None
        if now - self._stalled_since < _STALL_EVICT_S:
            return None
        victim = max(candidates, key=lambda request: request.num_computed_tokens)
        if self._holds_unified_kv_handoff(victim):
            self._stalled_since = None
            self._finish_preempted_unified_kv_request(victim, request_error_ids)
            return None
        if victim.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            self.finished_recving_kv_req_ids.discard(victim.request_id)
            self.failed_recving_kv_req_ids.discard(victim.request_id)
        self._discard_unified_kv_c4a_permutation(victim)
        self._free_request_blocks(victim)
        self.encoder_cache_manager.free(victim)
        self._inflight_prefills.discard(victim)
        logger.warning(
            "Scheduler stalled for %.0f s with nothing running; freeing the KV of "
            "loaded waiting request %s (%d computed tokens, %d candidates)",
            now - self._stalled_since,
            victim.request_id,
            victim.num_computed_tokens,
            len(candidates),
        )
        was_preempted = victim.status == RequestStatus.PREEMPTED
        victim.status = (
            RequestStatus.PREEMPTED if was_preempted else RequestStatus.WAITING
        )
        victim.num_computed_tokens = 0
        if was_preempted:
            victim.num_preemptions += 1
        self._stalled_since = None
        return victim

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self._discard_unified_kv_c4a_permutation(request)
        if self._early_peer_fetch_install != "0":
            assert self.connector is not None
            self.connector.discard_early_peer_fetch_install(request.request_id)
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._inflight_prefills.discard(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _balance_pp_decode_phases(self) -> None:
        """Move requests out of the cadence phase due this step if it is larger.

        Under the PP decode cadence a request decodes every pp_size steps, so
        it stays in the phase of the step it first decoded in, which follows
        the arrival pattern. Its token interval is one step of every phase, and
        step time grows faster than the batch (CUDA graph padding, per-step
        host prep), so the phases' sizes should stay within one. Delaying a due
        request by k steps moves it to the phase k steps ahead; it then misses
        the token ring and gets its token ids resent, as for any missed turn.
        """
        pp_size = self.parallel_config.pipeline_parallel_size
        step = self.current_step
        loads = [0] * pp_size
        movable: list[tuple[int, Request]] = []
        for request in self.running:
            remaining = request.max_tokens - (
                request.num_output_tokens + request.num_output_placeholders
            )
            if request.is_prefill_chunk or remaining <= 0:
                continue
            phase = min(max(request.next_decode_eligible_step - step, 0), pp_size - 1)
            loads[phase] += 1
            # A request about to finish leaves its phase soon anyway.
            if phase == 0 and remaining > 2 * pp_size:
                movable.append((remaining, request))
        target = min(range(1, pp_size), key=loads.__getitem__)
        excess = (loads[0] - loads[target]) // 2
        if excess <= 0:
            return
        movable.sort(key=lambda item: item[0], reverse=True)
        for _, request in movable[:excess]:
            request.next_decode_eligible_step = step + target

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            if self.defer_block_free:
                # Record the in-flight step, to fence deferred block freeing.
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )
            # Drop from the in-flight-prefill set once it's no longer prefilling.
            if not request.is_prefill_chunk:
                self._inflight_prefills.discard(request)

        # Snapshot block IDs for routed experts before forward starts.
        # A concurrent schedule() may preempt requests and free blocks
        # before update_from_output runs; the snapshot survives that.
        # Use update() to preserve entries from the previous step that
        # have not yet been consumed by update_from_output (async
        # scheduling may call _update_after_schedule again before the
        # prior update_from_output runs).
        if self.enable_return_routed_experts:
            gid = self.routed_experts_mgr.attn_gid
            self._re_block_ids.update(
                {
                    rid: self.kv_cache_manager.get_blocks(rid).get_block_ids()[gid]
                    for rid in num_scheduled_tokens
                }
            )

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int]] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        request_generations: list[int] = []
        resumed_req_ids = set()
        recent = self.recent_step_scheduled_req_ids
        ring_req_ids = (
            recent[0]
            if self.use_v1_pp_decode_cadence and len(recent) == recent.maxlen
            else set()
        )

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            request_generations.append(req.request_generation)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            if idx >= num_running_reqs:
                resumed_req_ids.add(req_id)
            if not self.use_v2_model_runner:  # noqa: SIM102
                if req_id not in self.prev_step_scheduled_req_ids and (
                    idx >= num_running_reqs or req_id not in ring_req_ids
                ):
                    all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
            request_generations=request_generations,
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0

        lo, hi = get_mm_features_in_window(
            mm_features,
            start=num_computed_tokens,
            end=num_computed_tokens + num_new_tokens + shift_computed_tokens,
        )
        # For encoder-decoder, all inputs sit at start_pos=0, so lo=0 always.
        if self.is_encoder_decoder:
            lo = 0

        for i in range(lo, hi):
            mm_feature = mm_features[i]
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = max(
                    0, start_pos - (num_computed_tokens + shift_computed_tokens)
                )
                break
            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens + shift_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = start_pos - (
                        num_computed_tokens + shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(
                num_encoder_tokens, num_computed_tokens + num_new_tokens - start_pos
            )
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    @property
    def pending_admission_results(self) -> tuple[object, ...]:
        """Return worker admission results accepted for diagnostics only."""
        return tuple(self._pending_admission_results)

    def _find_admission_manager(self, layer_name: str, namespace_id: int) -> Any | None:
        groups = self.kv_cache_config.kv_cache_groups
        managers = self.kv_cache_manager.coordinator.single_type_managers
        for group, manager in zip(groups, managers, strict=True):
            if layer_name not in group.layer_names:
                continue
            if getattr(manager, "namespace_id", None) != namespace_id:
                return None
            if not hasattr(manager, "validate_admission_plan"):
                return None
            return manager
        return None

    def _release_queued_admission_reservation(self, identity: tuple) -> None:
        """Release only the target owned by one queued command identity."""
        self._queued_admission_command_identities.discard(identity)
        target_key = self._queued_admission_target_by_identity.pop(identity, None)
        if target_key is not None:
            self._queued_admission_targets.discard(target_key)

    def _consume_admission_worker_meta(
        self, worker_meta: object, _seen_meta: set[int] | None = None
    ) -> None:
        """Reconcile staged candidates and commit completed installs."""
        top_level = _seen_meta is None
        if top_level:
            if worker_meta is self._last_admission_worker_meta:
                return
            self._last_admission_worker_meta = worker_meta
            _seen_meta = set()
        assert _seen_meta is not None
        meta_id = id(worker_meta)
        if meta_id in _seen_meta:
            return
        _seen_meta.add(meta_id)

        if type(worker_meta).__name__ == "MultiKVConnectorWorkerMetadata":
            for child_meta in getattr(worker_meta, "metadata", ()):
                if child_meta is not None:
                    self._consume_admission_worker_meta(child_meta, _seen_meta)
            return
        if not isinstance(worker_meta, UnifiedKVAdmissionWorkerMetadata):
            return

        results = getattr(worker_meta, "results", ())
        staged_candidates = getattr(worker_meta, "staged_candidates", ())
        if not isinstance(results, tuple) or not isinstance(staged_candidates, tuple):
            return
        # Older workers put staging-only results in ``results``. Newer workers
        # expose them separately, but accepting both keeps the wire transition
        # compatible without changing the worker-side protocol here.
        all_results = (*results, *staged_candidates)
        accepted: set[tuple[str, tuple]] = set()
        for result in all_results:
            request_id = getattr(result, "request_id", None)
            namespace_id = getattr(result, "namespace_id", None)
            layer_name = getattr(result, "layer_name", None)
            logical_page_id = getattr(result, "logical_page_id", None)
            action = getattr(result, "action", None)
            request_generation = getattr(result, "request_generation", 0)
            request = (
                self.requests.get(request_id) if isinstance(request_id, str) else None
            )
            generation_mismatch = request is not None and request_generation != getattr(
                request, "request_generation", 0
            )
            stale_request = (
                request is None
                or request.is_finished()
                or request_id in self.finished_req_ids
                or generation_mismatch
            )
            if stale_request:
                staged_epoch = getattr(result, "fetch_epoch", None)
                if (
                    isinstance(request_id, str)
                    and request_id
                    and isinstance(namespace_id, int)
                    and not isinstance(namespace_id, bool)
                    and isinstance(layer_name, str)
                    and layer_name
                    and isinstance(logical_page_id, int)
                    and not isinstance(logical_page_id, bool)
                    and logical_page_id >= 0
                    and isinstance(staged_epoch, int)
                    and not isinstance(staged_epoch, bool)
                    and staged_epoch >= 0
                ):
                    identity = (
                        request_id,
                        namespace_id,
                        request_generation,
                        layer_name,
                        logical_page_id,
                        staged_epoch,
                    )
                    if identity not in self._admission_result_identities:
                        self._admission_result_identities.add(identity)
                        self._record_unified_kv_admission_rejection(
                            "stale_generation"
                            if generation_mismatch
                            else "stale_request"
                        )
            if (
                request is None
                or request.is_finished()
                or request_id in self.finished_req_ids
                or not request_id
                or isinstance(request_generation, bool)
                or not isinstance(request_generation, int)
                or request_generation < 0
                or request_generation != getattr(request, "request_generation", 0)
                or isinstance(namespace_id, bool)
                or not isinstance(namespace_id, int)
                or not isinstance(layer_name, str)
                or not layer_name
                or isinstance(logical_page_id, bool)
                or not isinstance(logical_page_id, int)
                or logical_page_id < 0
                or action not in ("install", "staging_only")
            ):
                continue
            replacement = getattr(result, "victim_logical_page_id", None) is not None
            if replacement and not self.unified_kv_replacement_enabled:
                self._record_unified_kv_admission_rejection("replacement_disabled")
                continue
            manager = self._find_admission_manager(layer_name, namespace_id)
            if manager is None:
                continue

            target_block_id = getattr(result, "target_block_id", None)
            copy_completed = getattr(result, "copy_completed", None)
            if not isinstance(copy_completed, bool):
                continue
            if action == "staging_only":
                if copy_completed or target_block_id is not None:
                    continue
            elif (
                not copy_completed
                or isinstance(target_block_id, bool)
                or not isinstance(target_block_id, int)
                or target_block_id < 0
            ):
                continue

            if not replacement and any(
                getattr(result, name, None) is not None
                for name in (
                    "victim_logical_page_id",
                    "victim_version",
                    "victim_fetch_epoch",
                    "victim_score",
                )
            ):
                continue
            staged_version = getattr(result, "staged_version", None)
            staged_epoch = getattr(result, "fetch_epoch", None)
            worker_step = getattr(result, "worker_step", None)
            staged_score = getattr(result, "staged_score", None)
            if (
                isinstance(staged_version, bool)
                or not isinstance(staged_version, int)
                or staged_version < 0
                or isinstance(staged_epoch, bool)
                or not isinstance(staged_epoch, int)
                or staged_epoch < 0
                or isinstance(worker_step, bool)
                or not isinstance(worker_step, int)
                or worker_step < 0
            ):
                continue
            if staged_score is not None:
                if isinstance(staged_score, bool) or not isinstance(
                    staged_score, (int, float)
                ):
                    continue
                try:
                    if not math.isfinite(float(staged_score)):
                        continue
                except (TypeError, ValueError, OverflowError):
                    continue

            identity = (
                request_id,
                namespace_id,
                request_generation,
                layer_name,
                logical_page_id,
                staged_epoch,
            )
            lifecycle_identity = (action, identity)
            if lifecycle_identity in accepted:
                continue
            if action == "install" and identity in self._admission_result_identities:
                continue

            if action == "staging_only":
                reconcile = getattr(manager, "reconcile_staged_candidate", None)
                if reconcile is None:
                    continue
                try:
                    if not reconcile(result):
                        self._merge_manager_reconcile_diagnostics(manager)
                        self._record_unified_kv_admission_rejection(
                            "candidate_reconcile_reject"
                        )
                        self._staged_candidate_identities.add(identity)
                        continue
                except (TypeError, ValueError, KeyError, RuntimeError):
                    self._merge_manager_reconcile_diagnostics(manager)
                    self._record_unified_kv_admission_rejection(
                        "candidate_reconcile_reject"
                    )
                    self._staged_candidate_identities.add(identity)
                    continue
                try:
                    plan = manager.plan_staged_admission(
                        request_id,
                        logical_page_id,
                        score=0.0 if staged_score is None else float(staged_score),
                        expected_version=staged_version,
                        expected_epoch=staged_epoch,
                        request_generation=request_generation,
                        excluded_block_ids=(
                            block_id
                            for namespace, block_id in self._queued_admission_targets
                            if namespace == namespace_id
                        ),
                    )
                    if (
                        plan.action != "install"
                        or (
                            plan.victim_key is not None
                            and not self.unified_kv_replacement_enabled
                        )
                        or not manager.validate_admission_plan(plan)
                    ):
                        self._record_unified_kv_admission_rejection(
                            "candidate_no_install_target"
                        )
                        accepted.add(lifecycle_identity)
                        if identity not in self._staged_candidate_identities:
                            self._staged_candidate_identities.add(identity)
                            self._pending_admission_results.append(result)
                        continue
                    if not self.queue_unified_kv_admission_plan(plan, layer_name):
                        self._record_unified_kv_admission_rejection(
                            "candidate_plan_exception"
                        )
                        continue
                    if identity not in self._staged_candidate_identities:
                        self._staged_candidate_identities.add(identity)
                        self._pending_admission_results.append(result)
                except (
                    AttributeError,
                    TypeError,
                    ValueError,
                    KeyError,
                    RuntimeError,
                    OverflowError,
                ):
                    self._record_unified_kv_admission_rejection(
                        "candidate_plan_exception"
                    )
                    self._staged_candidate_identities.add(identity)
                    continue
                accepted.add(lifecycle_identity)
                if identity not in self._staged_candidate_identities:
                    self._staged_candidate_identities.add(identity)
                    self._pending_admission_results.append(result)
                continue

            staged_key = ResidencyKey(
                namespace_id,
                request_id,
                logical_page_id,
                request_generation,
            )
            if replacement:
                try:
                    victim_key = ResidencyKey(
                        namespace_id,
                        result.victim_request_id,
                        result.victim_logical_page_id,
                        result.victim_request_generation,
                    )
                    plan = AdmissionPlan(
                        staged_key=staged_key,
                        action="install",
                        target_block_id=target_block_id,
                        victim_key=victim_key,
                        expected_staged_version=staged_version,
                        expected_staged_epoch=staged_epoch,
                        expected_victim_version=result.victim_version,
                        expected_victim_epoch=result.victim_fetch_epoch,
                        staged_score=staged_score,
                        victim_score=result.victim_score,
                    )
                except (TypeError, ValueError):
                    continue
            else:
                plan = AdmissionPlan(
                    staged_key=staged_key,
                    action="install",
                    target_block_id=target_block_id,
                    expected_staged_version=staged_version,
                    expected_staged_epoch=staged_epoch,
                    staged_score=staged_score,
                )
            try:
                if not manager.validate_admission_plan(plan):
                    self._record_unified_kv_admission_rejection(
                        "install_validate_reject"
                    )
                    self._release_queued_admission_reservation(identity)
                    self._admission_result_identities.add(identity)
                    continue
            except (TypeError, ValueError, KeyError, RuntimeError):
                self._record_unified_kv_admission_rejection("install_validate_reject")
                self._release_queued_admission_reservation(identity)
                self._admission_result_identities.add(identity)
                continue
            commit_result = getattr(manager, "commit_admission_result", None)
            cache_result = getattr(manager, "cache_admission_result", None)
            if replacement:
                transaction = ReplacementTransaction(
                    ReplacementTransactionKey.from_result(result)
                )
                transaction.prepare()
                transaction.mark_backed_up()
                transaction.mark_copied()
                replacement_result = None
                try:
                    replacement_result = manager.commit_replacement_transaction(
                        transaction
                    )
                    manager.finalize_replacement_transaction(transaction)
                    self._record_unified_kv_admission_runtime("scheduler_commits")
                    finalize = admission_command_from_result(result, phase="commit")
                    self.queue_unified_kv_admission_commands(
                        UnifiedKVAdmissionCommandMetadata(commands=(finalize,))
                    )
                except (TypeError, ValueError, KeyError, RuntimeError):
                    if replacement_result is not None:
                        manager.rollback_replacement_transaction(
                            transaction, replacement_result.snapshot
                        )
                    rollback = admission_command_from_result(result, phase="rollback")
                    self.queue_unified_kv_admission_commands(
                        UnifiedKVAdmissionCommandMetadata(commands=(rollback,))
                    )
                    self._record_unified_kv_admission_rejection(
                        "replacement_commit_reject"
                    )
                self._release_queued_admission_reservation(identity)
                accepted.add(identity)
                continue
            if commit_result is not None:
                if cache_result is not None:
                    cache_result(result)
                try:
                    if not commit_result(result):
                        self._record_unified_kv_admission_rejection(
                            "install_commit_reject"
                        )
                        self._release_queued_admission_reservation(identity)
                        self._admission_result_identities.add(identity)
                        continue
                except (TypeError, ValueError, KeyError, RuntimeError):
                    self._record_unified_kv_admission_rejection("install_commit_reject")
                    self._release_queued_admission_reservation(identity)
                    self._admission_result_identities.add(identity)
                    continue
            if cache_result is not None and commit_result is None:
                cache_result(result)
            if commit_result is not None or cache_result is not None:
                self._record_unified_kv_admission_runtime("scheduler_commits")
            self._release_queued_admission_reservation(identity)
            accepted.add(identity)
            if identity not in self._admission_result_identities:
                self._admission_result_identities.add(identity)
                self._pending_admission_results.append(result)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats
        if self._ukv_trace is not None:
            loading = loaded = new = 0
            for request in itertools.chain(self.waiting, self.skipped_waiting):
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    loading += 1
                elif request.num_computed_tokens > 0:
                    loaded += 1
                else:
                    new += 1
            self._ukv_trace.log(
                "ukvstep",
                tokens=scheduler_output.total_num_scheduled_tokens,
                reqs=len(num_scheduled_tokens),
                running=len(self.running),
                loading=loading,
                loaded=loaded,
                new=new,
            )

        # Every GPU write enqueued by this and earlier steps has completed, so it is
        # safe to return deferred-free blocks to the pool.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        for request_id in scheduler_output.request_error_ids:
            error_request = self._pending_request_errors.pop(request_id)
            outputs[error_request.client_index].append(
                EngineCoreOutput(
                    request_id=error_request.request_id,
                    new_token_ids=[],
                    finish_reason=error_request.get_finished_reason(),
                    stop_reason=error_request.stop_reason,
                    events=error_request.take_events(),
                    trace_headers=error_request.trace_headers,
                )
            )
        spec_decoding_stats: SpecDecodingStats | None = None

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids,
                num_scheduled_tokens,
            )

        if self._drain_unified_kv_ctrl():
            with self._deferring_block_returns():
                self._apply_unified_kv_warm_releases()
        # Worker metadata may be required by request_finished() below. Consume
        # it before finished requests are freed; transfer completion signals are
        # deliberately handled later because those requests may still be running.
        if (
            kv_connector_output
            and kv_connector_output.kv_connector_worker_meta is not None
        ):
            worker_meta = kv_connector_output.kv_connector_worker_meta
            self._consume_admission_worker_meta(worker_meta)
            if self.connector is not None:
                self.connector.update_connector_worker_meta(worker_meta)
                with self._deferring_block_returns():
                    self._apply_unified_kv_warm_releases()
                self._apply_unified_kv_swapped_block_evictions()

        # Persist per-step routed experts into the scheduler-side slot
        # buffer (CPU->CPU fancy-index assign; ~few MB per step).
        # MUST precede the per-request routing reads below: stopped
        # requests may terminate on tokens generated in this very step,
        # whose routing was just D2H'd into model_runner_output.
        routing_data = None
        routing_offsets: dict[str, int] = {}
        if model_runner_output.routed_experts is not None:
            re = model_runner_output.routed_experts
            self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)
            routing_data = re.routing_data.astype(
                self.routed_experts_mgr.routed_experts_by_slot.dtype,
                copy=False,
            )
            # Build offset map using model runner's request order
            # (input_batch ordering), NOT scheduler dict order.
            offset = 0
            for rid in model_runner_output.req_ids:
                routing_offsets[rid] = offset
                offset += num_scheduled_tokens[rid]

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        output_generations = getattr(model_runner_output, "request_generations", ())
        output_generation_by_req = (
            dict(zip(model_runner_output.req_ids, output_generations, strict=True))
            if len(output_generations) == len(model_runner_output.req_ids)
            else {}
        )
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue
            output_generation = output_generation_by_req.get(req_id)
            if (
                output_generation is not None
                and output_generation != request.request_generation
            ):
                self._record_unified_kv_admission_rejection("stale_generation")
                continue

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_rejected
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            status_before_stop = request.status
            if status_before_stop == RequestStatus.PREEMPTED:
                # PP batch_queue > 1: request was preempted after its final
                # prefill chunk was dispatched; its KV blocks are already freed.
                continue
            num_output_tokens_before = len(request._output_token_ids)

            # Check for stop and update request status.
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if new_token_ids and self.structured_output_manager.should_advance(request):
                struct_output_request = request.structured_output_request
                assert struct_output_request is not None
                assert struct_output_request.grammar is not None
                if not struct_output_request.grammar.accept_tokens(  # type: ignore[union-attr]
                    req_id, new_token_ids
                ):
                    logger.error(
                        "Unexpected: grammar rejected tokens %s for request %s. "
                        "Terminating request.",
                        new_token_ids,
                        req_id,
                    )
                    request.status = RequestStatus.FINISHED_ERROR
                    request.resumable = False
                    stopped = True

            routed_experts = None
            if (
                self.enable_return_routed_experts
                and routing_data is not None
                and new_token_ids
            ):
                req_offset = routing_offsets[req_id]
                end = req_offset + num_tokens_scheduled
                block_ids = self._re_block_ids.pop(req_id, [])
                if num_output_tokens_before == 0:
                    # Prefill completed: read full prompt routing from
                    # slot buffer using the block-ID snapshot taken at
                    # schedule time (immune to async preemption).
                    if (
                        request.sampling_params is not None
                        and request.sampling_params.routed_experts_prompt_start
                        is not None
                    ):
                        prompt_start = (
                            request.sampling_params.routed_experts_prompt_start
                        )
                        assert prompt_start < request.num_prompt_tokens
                    else:
                        prompt_start = 0
                    routed_experts = self.routed_experts_mgr.get(
                        block_ids,
                        request.num_prompt_tokens,
                        token_start=prompt_start,
                    )
                else:
                    if scheduled_spec_token_ids:
                        # Spec decode: accepted tokens at the START of
                        # the scheduled range, rejected at the end.
                        routed_experts = routing_data[
                            req_offset : req_offset + len(new_token_ids)
                        ]
                    else:
                        # Normal decode / re-prefill: token(s) at the END.
                        routed_experts = routing_data[end - len(new_token_ids) : end]

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params = self._free_request(request)
                    if request.status == RequestStatus.FINISHED_ERROR:
                        # Freeing can fail a request that cannot publish its
                        # KV (see _settle_unified_kv_c4a_permutation).
                        finish_reason = request.get_finished_reason()

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            # Extract sample logprobs if needed.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or stopped
            ):
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=request.take_prefill_stats(),
                        kv_transfer_params=kv_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # This is a rare case and unlikely to impact performance.
            self.waiting.remove_requests(stopped_preempted_reqs)
            self.skipped_waiting.remove_requests(stopped_preempted_reqs)

        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            requests = [self.requests[req_id] for req_id in failed_kv_load_req_ids]
            self.finish_requests(failed_kv_load_req_ids, RequestStatus.FINISHED_ERROR)
            for request in requests:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        if self._leash_eager_reclaim and scheduler_output.num_scheduled_tokens:
            for req_id in scheduler_output.num_scheduled_tokens:
                req = self.requests.get(req_id)
                if (
                    req is not None
                    and not req.is_finished()
                    and req.num_computed_tokens > 0
                ):
                    self.kv_cache_manager.remove_skipped_blocks(
                        request_id=req_id,
                        total_computed_tokens=req.num_computed_tokens,
                        num_prompt_tokens=req.num_prompt_tokens,
                    )

        self._complete_ready_zero_token_imports(outputs)

        # Worker-side KV connector stats from the model runner output.
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        self._merge_unified_kv_admission_stats(kv_connector_stats)
        if self.connector:
            # Scheduler-side KV connector stats collected after connector update.
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        return engine_core_outputs

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.skipped_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        if self.policy == SchedulingPolicy.FCFS:
            return self.skipped_waiting or self.waiting or None

        # PRIORITY mode: compare queue heads when both queues are non-empty.
        if self.waiting and self.skipped_waiting:
            waiting_req = self.waiting.peek_request()
            skipped_req = self.skipped_waiting.peek_request()
            return self.waiting if waiting_req < skipped_req else self.skipped_waiting

        return self.waiting or self.skipped_waiting or None

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self._enqueue_waiting_request(request)
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Defer the free by the drafter's look-ahead so an entry stays
        # referenced until the drafter's +1 read has also passed it, mirroring
        # the shift the encoder scheduling path applies.
        spec_lookahead = 1 if self.use_eagle else 0

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif (
                start_pos + num_tokens + spec_lookahead
                <= request.num_computed_tokens - request.num_output_placeholders
            ):
                # Processed, stored in the decoder KV cache, and far enough past
                # the placeholder range (plus the drafter's look-ahead) that no
                # rejection or drafter gather can reference it.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if (
                request.is_prefill_chunk
                or (request.max_tokens is not None and request.max_tokens <= 1)
                or (
                    request.kv_transfer_params is not None
                    and request.kv_transfer_params.get("do_remote_decode")
                )
            ):
                # Ignore draft tokens for prefill chunks and prefill-only
                # (max_tokens<=1 / do_remote_decode) requests so PP batch-queue
                # pipelining never schedules a bogus spec-decode step after the
                # final prefill chunk is already in flight.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)  # type: ignore[union-attr]
            request.spec_token_ids = spec_token_ids

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Filter out spec tokens which do not adhere to the grammar.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                assert metadata is not None and metadata.grammar is not None
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.connector is not None:
                self.connector.on_new_request(request)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[tuple[str, int]]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            Tuple of (req_id, client_index) for requests that were aborted. Will not
            include any that were already finished.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.skipped_waiting.remove_requests(waiting_requests_to_remove)

        # Drain any out-of-band load completions before checking
        # WAITING_FOR_REMOTE_KVS, otherwise a load whose workers all reported
        # done before this abort would keep delay_free_blocks=True forever.
        self._drain_unified_kv_ctrl()

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                delay_free_blocks = (
                    request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)

        return [(r.request_id, r.client_index) for r in valid_requests]

    def _purge_queued_admission_request(
        self, request_id: str, request_generation: int | None = None
    ) -> None:
        """Release command reservations for one request generation."""
        identities = {
            identity
            for identity in self._queued_admission_command_identities
            if identity[0] == request_id
            and (
                request_generation is None
                or len(identity) < 3
                or identity[2] == request_generation
            )
        }
        self._queued_admission_command_identities.difference_update(identities)
        for identity in identities:
            target_key = self._queued_admission_target_by_identity.pop(identity, None)
            if target_key is not None:
                self._queued_admission_targets.discard(target_key)

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> dict[str, Any] | None:
        assert request.is_finished()
        if self._ukv_trace is not None:
            self._ukv_trace.mark(request, "finished")

        self._register_promoted_keys(request.request_id)
        self._inflight_prefills.discard(request)
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            cleanup = getattr(manager, "cleanup_staged_admission", None)
            if cleanup is not None:
                cleanup(request.request_id, request.request_generation)
        self._purge_queued_admission_request(
            request.request_id, request.request_generation
        )
        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        export_queued = False
        if (
            connector_delay_free_blocks
            and self.unified_kv_store_export_at_handoff
            and not is_unified_kv_import(request.kv_transfer_params)
        ):
            export_queued = self._offer_unified_kv_handoff(request)
        if export_queued and kv_xfer_params is not None:
            # The store has the prompt: a consumer whose restore would carry
            # nothing past it can skip the restore.
            kv_xfer_params["ukv_prompt_exported"] = True
        if self._early_peer_fetch_install != "0":
            assert self.connector is not None
            self.connector.settle_early_peer_fetch_install(
                request.request_id, export_queued
            )
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self._admission_result_identities = {
            identity
            for identity in self._admission_result_identities
            if not (
                identity[0] == request_id
                and (len(identity) < 3 or identity[2] == request.request_generation)
            )
        }
        self._staged_candidate_identities = {
            identity
            for identity in self._staged_candidate_identities
            if not (
                identity[0] == request_id
                and (len(identity) < 3 or identity[2] == request.request_generation)
            )
        }
        self._pending_admission_results = deque(
            result
            for result in self._pending_admission_results
            if not (
                getattr(result, "request_id", None) == request_id
                and getattr(result, "request_generation", 0)
                == request.request_generation
            )
        )
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)
        elif self._leash_ledger is not None and not is_unified_kv_import(
            request.kv_transfer_params
        ):
            self._leash_ledger.transition_local_to_lent(
                request.request_id, request.num_prompt_tokens
            )

        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        if self._leash_ledger is not None:
            self._leash_ledger.release_all(request.request_id)
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            cleanup = getattr(manager, "cleanup_staged_admission", None)
            if cleanup is not None:
                cleanup(request.request_id, request.request_generation)
        self._free_request_blocks(request)
        if self._ukv_trace is not None:
            self._ukv_trace.emit(request)
        del self.requests[request.request_id]

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def _free_request_blocks(self, request: Request):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        self._register_promoted_keys(request.request_id)
        if not self.defer_block_free or (
            # Last scheduled step already processed: no in-flight write remains
            # (always the case for a normal finish), so free now.
            request.last_sched_seq <= self.processed_step_seq
        ):
            self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _drain_deferred_frees(self):
        """Return deferred blocks whose fence step has completed.

        Entries are appended with monotonically non-decreasing fences, so
        stop at the first one that is still pending.
        """
        while self.deferred_frees:
            fence, _ = self.deferred_frees[0]
            if fence > self.processed_step_seq:
                break
            _, blocks = self.deferred_frees.popleft()
            # Free in reverse order so that the tail blocks are evicted first.
            self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        if self._pause_state == PauseState.PAUSED_NEW:
            return len(self.running)
        num_waiting = (
            len(self.waiting)
            + len(self.skipped_waiting)
            - self.num_waiting_for_streaming_input
        )
        return num_waiting + len(self.running)

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        if self.connector is None:
            return False
        # Finished requests waiting on delayed connector cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_in_queues = (
            len(self.waiting) + len(self.skipped_waiting) + len(self.running)
        )
        return len(self.requests) > num_in_queues

    def has_requests(self) -> bool:
        # Override the interface default to also keep the engine alive while a
        # connector still has pending push work (e.g. push-mode WRITE transfers
        # in flight after all "live" requests have finished). Without this hook
        # the engine would quiesce before the connector can drain completions.
        # TODO: replace with a more general mechanism for connectors to keep
        # the scheduler alive.
        return (
            self.has_unfinished_requests()
            or self.has_finished_requests()
            or (self.connector is not None and self.connector.has_pending_push_work())
        )

    def should_drain_before_schedule(self) -> bool:
        """Whether to take the oldest in-flight step's output before
        scheduling the next step (UNIFIED_KV_DRAIN_BEFORE_SCHEDULE).

        That output may report an async KV load done, so the next step
        computes the request instead of the one after it. Only while a load
        is in flight and the next step would leave token budget unused; new
        requests count with their whole prompt.
        """
        if not self._drain_before_schedule or self._pause_state != PauseState.UNPAUSED:
            return False
        waiting = list(itertools.chain(self.waiting, self.skipped_waiting))
        if not any(self._is_loading_remote_kvs(request) for request in waiting):
            return False
        num_tokens = 0
        for request in itertools.chain(self.running, waiting):
            num_tokens += self._num_next_step_tokens(request)
            if num_tokens >= self.max_num_scheduled_tokens:
                return False
        return True

    def _is_loading_remote_kvs(self, request: Request) -> bool:
        return (
            request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id not in self.finished_recving_kv_req_ids
        )

    def _load_lookahead_tokens(
        self,
        num_scheduled_tokens: dict[str, int],
        step_skipped_waiting: RequestQueue,
    ) -> int:
        """Tokens of async loads to admit once this step's budget is spent
        (UNIFIED_KV_LOAD_LOOKAHEAD_STEPS).

        The work known for the next steps is what running requests have left
        after this step plus the remaining tokens of loading and loaded
        requests. A load admitted now computes two steps later, as the batch
        queue already holds the next step.
        """
        if self._load_lookahead_steps <= 0 or self.connector is None:
            return 0
        target = self._load_lookahead_steps * self.max_num_scheduled_tokens
        known = 0
        ignore_cold = self._producer_sjf and self._load_lookahead_sjf_ignore_cold
        for request in self.running:
            rem = max(
                request.num_tokens
                - request.num_computed_tokens
                - num_scheduled_tokens.get(request.request_id, 0),
                0,
            )
            if ignore_cold and rem > self._producer_sjf_cold_threshold:
                continue
            known += rem
        for request in itertools.chain(
            self.waiting, self.skipped_waiting, step_skipped_waiting
        ):
            if (
                request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                or request.num_computed_tokens > 0
            ):
                rem = max(request.num_tokens - request.num_computed_tokens, 0)
                if ignore_cold and rem > self._producer_sjf_cold_threshold:
                    continue
                known += rem
        return max(target - known, 0)

    def _with_load_lookahead_watermark(
        self, reserved_blocks: dict[int | None, int]
    ) -> dict[int | None, int]:
        """``reserved_blocks`` plus UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS
        in the main block pool."""
        reserved = dict(reserved_blocks)
        reserved[None] = reserved.get(None, 0) + self._load_lookahead_min_free_blocks
        return reserved

    def _num_next_step_tokens(self, request: Request) -> int:
        """Tokens ``request`` could take in the next step, as in schedule()."""
        if request.status == RequestStatus.RUNNING:
            if (
                request.num_output_placeholders > 0
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ) or self.current_step + 1 < request.next_decode_eligible_step:
                return 0
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            threshold = self.scheduler_config.long_prefill_token_threshold
            if 0 < threshold < num_new_tokens:
                num_new_tokens = threshold
            return max(num_new_tokens, 0)
        if self._is_loading_remote_kvs(request) or (
            request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        ):
            return 0
        return max(request.num_tokens - request.num_computed_tokens, 1)

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        self.run_post_dispatch_work(dispatched=False)
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # For async scheduling, any output frames already in flight at
                # preemption time are now stale and must be discarded when they
                # return. num_output_placeholders is exactly that count: 0 if
                # the engine has drained (e.g. pause_generation(keep) waited
                # for idle), 1 for vanilla async mid-step, or 1 + spec/PP frames
                # otherwise.
                request.async_tokens_to_discard = request.num_output_placeholders
                request.num_output_placeholders = 0

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()
            self.recent_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            num_skipped_waiting_reqs=len(self.skipped_waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        logger.debug_once("[shutdown] Scheduler: start")
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()
        if self._ukv_ctrl is not None:
            self._ukv_ctrl.close()
        if self._ukv_cmd is not None:
            self._ukv_cmd.close()

        if self.ec_connector is not None:
            self.ec_connector.shutdown()

        logger.debug_once("[shutdown] Scheduler: complete")

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def _cap_before_short_final_chunk(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """Shorten a producer prefill chunk so the last one is a prefill row.

        Returns the chunk length that leaves either no prompt tokens or more
        than the longest decode row, possibly 0.
        """
        limit = self._max_decode_row_tokens
        remaining = request.num_prompt_tokens - num_computed_tokens - num_new_tokens
        if (
            num_new_tokens <= 0
            or not 0 <= remaining <= limit
            or (remaining == 0 and num_new_tokens > limit)
        ):
            return num_new_tokens
        params = request.kv_transfer_params
        if not (params and params.get("do_remote_decode")):
            return num_new_tokens
        if remaining == 0:
            # Only a shorter cache hit could make this one a prefill row.
            logger.warning(
                "Unified KV producer request %s computes only its last %d "
                "prompt token(s); it has no warm top-k and will fail closed.",
                request.request_id,
                num_new_tokens,
            )
            return num_new_tokens
        return max(num_new_tokens - (limit + 1 - remaining), 0)

    @staticmethod
    def _runs_final_producer_chunk(request: Request, num_new_tokens: int) -> bool:
        """Whether this step is the producer request's last forward here."""
        start = request.num_computed_tokens
        if not start < request.num_prompt_tokens <= start + num_new_tokens:
            return False
        params = request.kv_transfer_params
        return bool(params and params.get("do_remote_decode")) and (
            request.max_tokens == 1
        )

    def _queue_unified_kv_early_installs(
        self, num_scheduled_tokens: dict[str, int]
    ) -> None:
        """Send producer page-table rows with the final prefill chunk.

        The rows are final once this chunk is allocated, and the request's
        id reaches a consumer only with its handoff, after this step's output.
        """
        if self._early_peer_fetch_install == "0":
            return
        assert self.connector is not None
        for req_id, num_new_tokens in num_scheduled_tokens.items():
            request = self.requests[req_id]
            if not self._runs_final_producer_chunk(request, num_new_tokens):
                continue
            self.connector.queue_early_peer_fetch_install(
                req_id,
                self.kv_cache_manager.get_block_ids(req_id),
                export_expected=self.unified_kv_store_export_at_handoff
                and self.connector.expects_unified_kv_handoff_export(
                    request.num_prompt_tokens
                ),
            )

    def _queue_unified_kv_c4a_permutations(
        self, num_scheduled_tokens: dict[str, int]
    ) -> None:
        """Have the workers regroup C4A pages of producer requests ending now.

        A request qualifies only if this step is its last forward here: any
        later step would address its pages through the worker's block table,
        which keeps the pre-permutation layout.
        """
        if not self._c4a_permute_enabled:
            return
        assert self.connector is not None
        for req_id, num_new_tokens in num_scheduled_tokens.items():
            request = self.requests[req_id]
            if not self._runs_final_producer_chunk(request, num_new_tokens):
                continue
            layout = self.kv_cache_manager.get_unified_kv_c4a_layout(
                req_id, request.num_prompt_tokens
            )
            if layout is None:
                continue
            first_page, num_pages, block_ids = layout
            self.connector.queue_unified_kv_c4a_permute(
                req_id,
                num_prompt_tokens=request.num_prompt_tokens,
                first_private_page=first_page,
                num_pages=num_pages,
                block_ids=block_ids,
            )

    def _discard_unified_kv_c4a_permutation(self, request: Request) -> None:
        """Drop a pending permutation whose layout will never be published.

        The workers may already have moved the bytes, so the keys registered
        for the old layout no longer describe them.
        """
        if not self._c4a_permute_enabled:
            return
        assert self.connector is not None
        spec = self.connector.discard_unified_kv_c4a_permute(request.request_id)
        if spec is None:
            return
        C4A_PERMUTATION_STATS.discarded += 1
        evict = partial(
            self.kv_cache_manager.evict_unified_kv_c4a_keys,
            request.request_id,
            spec.first_private_page,
            spec.num_pages,
        )
        if "evict_c4a_keys" in self._post_dispatch_items:
            self._defer_to_post_dispatch(
                evict,
                next_dispatch=not getattr(self, "_in_dispatched_ahead", False),
            )
        else:
            evict()

    def _settle_unified_kv_c4a_permutation(self, request: Request) -> bool:
        """Mirror the workers' C4A permutation before block ids are read.

        Returns:
            False if the layouts cannot be proven identical; the request must
            then fail instead of publishing its block ids.
        """
        if not self._c4a_permute_enabled:
            return True
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            self._discard_unified_kv_c4a_permutation(request)
            return True
        assert self.connector is not None
        key_mode = self._c4a_permute_keys
        defer_item = "evict_c4a_keys" if key_mode == "evict" else "swap_block_keys"
        defer_keys = defer_item in self._post_dispatch_items
        try:
            plan = self.connector.plan_unified_kv_producer_layout(request)
        except C4APermutationMismatch as exc:
            failure: Exception = exc
            private_range = (exc.spec.first_private_page, exc.spec.num_pages)
        else:
            if plan is None:
                return True
            try:
                # Validates before mutating, so a failure leaves the
                # pre-permutation tables intact.
                key_work = self.kv_cache_manager.permute_unified_kv_pages(
                    request,
                    plan,
                    key_mode=key_mode,
                    defer_keys=defer_keys,
                )
            except (ValueError, KeyError) as exc:
                failure = exc
                private_range = (plan.first_private_page, plan.num_pages)
            else:
                if key_work is not None:
                    self._defer_to_post_dispatch(
                        key_work,
                        next_dispatch=not getattr(self, "_in_dispatched_ahead", False),
                    )
                C4A_PERMUTATION_STATS.record_plan(plan)
                return True
        C4A_PERMUTATION_STATS.mismatches += 1
        logger.error(
            "Unified KV C4A permutation of request %s could not be verified "
            "(%s); failing it instead of publishing its blocks.",
            request.request_id,
            failure,
        )
        evict_fail = partial(
            self.kv_cache_manager.evict_unified_kv_c4a_keys,
            request.request_id,
            *private_range,
        )
        if "evict_c4a_keys" in self._post_dispatch_items:
            self._defer_to_post_dispatch(
                evict_fail,
                next_dispatch=not getattr(self, "_in_dispatched_ahead", False),
            )
        else:
            evict_fail()
        return False

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector.
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            total_computed_tokens=request.num_computed_tokens,
            num_prompt_tokens=request.num_prompt_tokens,
        )

        if is_unified_kv_import(request.kv_transfer_params):
            if request.status in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            ):
                bundle_info = imported_c4a_bundle_frames(request.kv_transfer_params)
                if bundle_info is not None:
                    try:
                        geometry = self._ensure_import_geometry()
                        warm_by_layer = imported_warm_pages(
                            request.kv_transfer_params,
                            geometry,
                            request.num_prompt_tokens,
                        )
                        bundle_frames, first_priv = bundle_info
                        plan = plan_c4a_permutation(
                            warm_by_layer, len(bundle_frames), first_priv
                        )
                        self.kv_cache_manager.permute_unified_kv_pages(
                            request, plan, key_mode="evict", defer_keys=False
                        )
                    except (ValueError, KeyError) as exc:
                        logger.error(
                            "Imported C4A metadata permutation failed for %s: %s",
                            request.request_id,
                            exc,
                        )
                        request.status = RequestStatus.FINISHED_ERROR
        else:
            pre_swap_frames: tuple[int, ...] | None = None
            bundled_mgrs = self.kv_cache_manager.coordinator._bundled_managers()
            if (
                self._standalone_c4a_permute
                and bundled_mgrs
                and request.request_id in bundled_mgrs[0].req_to_blocks
            ):
                ref_frames = tuple(
                    b.block_id
                    for b in bundled_mgrs[0].req_to_blocks[request.request_id]
                )
                if all(
                    tuple(
                        b.block_id for b in m.req_to_blocks.get(request.request_id, ())
                    )
                    == ref_frames
                    for m in bundled_mgrs[1:]
                ):
                    pre_swap_frames = ref_frames
            settled_plan = None
            if self._c4a_permute_enabled and request.status in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            ):
                try:
                    settled_plan = self.connector.plan_unified_kv_producer_layout(
                        request
                    )
                except Exception:
                    settled_plan = None
            if not self._settle_unified_kv_c4a_permutation(request):
                request.status = RequestStatus.FINISHED_ERROR
            elif (
                settled_plan is not None
                and pre_swap_frames is not None
                and request.status
                in (
                    RequestStatus.FINISHED_STOPPED,
                    RequestStatus.FINISHED_LENGTH_CAPPED,
                )
            ):
                rec_fn = getattr(
                    self.connector, "record_published_c4a_bundle_frames", None
                )
                if rec_fn is not None:
                    rec_fn(
                        request.request_id,
                        pre_swap_frames[: settled_plan.num_pages],
                        settled_plan.first_private_page,
                    )

        block_ids = self.kv_cache_manager.get_block_ids(request.request_id)

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _offer_unified_kv_handoff(self, request: Request) -> bool:
        """Let exporters copy a handed-off prompt before its consumer decodes.

        The connector just built the handoff and queued the request's page
        table; an exporter that pins the prompt here queues the binding hold
        right behind it, so both reach the producer workers in one flush.

        Returns:
            Whether an export of the prompt was queued.
        """
        assert self.connector is not None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False
        get_handoff = getattr(self.connector, "get_unified_kv_producer_handoff", None)
        handoff = get_handoff(request.request_id) if get_handoff is not None else None
        if handoff is None:
            return False
        prefix = UnifiedKVHandoffPrefix(
            request, request.num_prompt_tokens, self.kv_cache_manager, handoff
        )
        if not self.connector.on_unified_kv_handoff(prefix):
            return False
        self.connector.hold_peer_fetch_binding(request.request_id)
        return True

    def _log_hit_probe(
        self, request: Request, num_local: int, num_external: int
    ) -> None:
        probe = self.kv_cache_manager.coordinator.probe_cache_hit(request, num_local)
        if probe is None:
            return
        reach, holders = probe
        logger.info(
            "UKV hit probe: request=%s prompt=%d local=%d local_if_held=%d "
            "external=%d held_by=%s",
            request.request_id,
            request.num_prompt_tokens,
            num_local,
            reach,
            num_external,
            ",".join(f"{k}:{v}" for k, v in sorted(holders.items())) or "-",
        )

    def _offer_unified_kv_checkpoint_tails(self) -> None:
        """Hand the checkpoint tails this step computes to an exporter.

        They are pinned by now, so the window may free them in later steps;
        a request preempted within this step already dropped its own.
        """
        for tail in self.kv_cache_manager.take_checkpoint_tails():
            if self.connector is None or not (
                self.connector.on_unified_kv_checkpoint_tail(tail)
            ):
                tail.lease.release()

    def _request_remaining_blocks(
        self,
        request: Request,
    ) -> dict[int | None, int]:
        """Per-pool blocks needed to hold the request's full sequence."""
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=request.request_id,
            num_tokens=full_num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
        )

    def _fit_chunk_tokens(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_lookahead_tokens: int,
    ) -> int:
        """Largest prefill chunk up to ``num_new_tokens`` whose blocks fit the
        free blocks now (UNIFIED_KV_FIT_CHUNKS_TO_KV), or 0.

        A chunk's sliding-window and compressor-state slots grow with its
        length, so a shorter chunk often fits where the budget's does not;
        the whole chunk may also fit where only the full-sequence check
        failed.
        """
        coordinator = self.kv_cache_manager.coordinator
        total_computed = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )

        def fits_tokens(num_tokens: int) -> bool:
            num_tokens_main_model = total_computed + num_tokens
            requirements = coordinator.get_num_blocks_to_allocate_by_pool(
                request_id=request.request_id,
                num_tokens=min(
                    num_tokens_main_model + num_lookahead_tokens, self.max_model_len
                ),
                new_computed_blocks=new_computed_blocks.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=total_computed,
                num_tokens_main_model=num_tokens_main_model,
            )
            return coordinator.can_allocate(requirements)

        def fits(units: int) -> bool:
            return fits_tokens(units * _FIT_CHUNK_ALIGN)

        if fits_tokens(num_new_tokens):
            return num_new_tokens
        lo = _FIT_CHUNK_MIN_TOKENS // _FIT_CHUNK_ALIGN
        hi = (num_new_tokens - 1) // _FIT_CHUNK_ALIGN
        if hi < lo or not fits(lo):
            return 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo * _FIT_CHUNK_ALIGN

    def _ukv_pool_free_blocks(self) -> dict[str, int]:
        block_pool = self.kv_cache_manager.block_pool
        free = {"main": block_pool.get_num_free_blocks()}
        for namespace_id, namespace in block_pool.namespace_pools.items():
            free[str(namespace_id)] = namespace.get_num_free_blocks()
        return free

    def _ukv_alloc_failure(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_lookahead_tokens: int,
        reserved_blocks: int | dict[int | None, int],
    ) -> dict[str, Any]:
        """Per-pool blocks this failed allocation needed, next to the free and
        reserved blocks it was checked against (UNIFIED_KV_REQ_TRACE)."""
        total_computed = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        num_tokens_main_model = total_computed + num_new_tokens
        need = self.kv_cache_manager.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=request.request_id,
            num_tokens=min(
                num_tokens_main_model + num_lookahead_tokens, self.max_model_len
            ),
            new_computed_blocks=new_computed_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=total_computed,
            num_tokens_main_model=num_tokens_main_model,
        )
        free = self._ukv_pool_free_blocks()
        key = lambda namespace_id: "main" if namespace_id is None else str(namespace_id)
        record: dict[str, Any] = {
            "tokens": num_new_tokens,
            "ext": num_external_computed_tokens,
            "need": {key(ns): n for ns, n in need.items() if n},
            "free": {key(ns): free.get(key(ns)) for ns, n in need.items() if n},
        }
        if isinstance(reserved_blocks, dict):
            record["reserved"] = {key(ns): n for ns, n in reserved_blocks.items() if n}
        elif reserved_blocks:
            record["reserved"] = reserved_blocks
        return record

    def _ukv_kv_census(self) -> dict[str, Any]:
        """Blocks held per pool by request state (UNIFIED_KV_KV_CENSUS_EVERY).

        A physical block counts once, for the first holder seen; blocks held
        by no request (export pins, pending frees) are what is left of the
        pool after the free and counted blocks.
        """
        assert self._ukv_trace is not None
        block_pool = self.kv_cache_manager.block_pool
        owners = block_pool._namespace_owner_by_block_object
        seen: set[int] = set()
        held: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        by_kind: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        num_requests: dict[str, int] = defaultdict(int)
        request_ids: dict[str, set[str]] = defaultdict(set)
        groups = self.kv_cache_config.kv_cache_groups
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            group_layers = groups[manager.kv_cache_group_id].layer_names
            first_layer = group_layers[0] if group_layers else ""
            if first_layer.endswith("swa_cache"):
                kind = "swa"
            elif first_layer.endswith("state_cache"):
                kind = "c4_state" if manager.block_size < 8 else "c128_state"
            elif len(group_layers) == 1:
                kind = "c4a"
            else:
                kind = "full"
            for req_id, blocks in manager.req_to_blocks.items():
                request = self.requests.get(req_id)
                if request is None or request.is_finished():
                    state = (
                        "fin_cold"
                        if self._ukv_trace.has_event(req_id, "warm_release")
                        else "fin_warm"
                    )
                elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    state = "loading"
                elif request.status == RequestStatus.RUNNING:
                    state = "running"
                elif request.num_computed_tokens > 0:
                    state = "loaded"
                else:
                    state = "waiting"
                counted = False
                for block in blocks:
                    if block.is_null or id(block) in seen:
                        continue
                    seen.add(id(block))
                    namespace = owners.get(id(block))
                    pool = "main" if namespace is None else str(namespace.namespace_id)
                    held[state][pool] += 1
                    by_kind[state][kind] += 1
                    counted = True
                if counted:
                    num_requests[state] += 1
                    request_ids[state].add(req_id)
        totals = {"main": block_pool.num_gpu_blocks}
        for namespace_id, namespace in block_pool.namespace_pools.items():
            totals[str(namespace_id)] = namespace.num_gpu_blocks
        return {
            "held": {state: dict(pools) for state, pools in held.items()},
            "by_kind": {state: dict(kinds) for state, kinds in by_kind.items()},
            "reqs": {state: len(ids) for state, ids in request_ids.items()},
            "requests": dict(num_requests),
            "free": self._ukv_pool_free_blocks(),
            "total": totals,
        }

    def _inflight_prefill_reserved_blocks(self) -> dict[int | None, int]:
        """Per-pool reservations for in-flight prefills."""
        reservations: dict[int | None, int] = {}
        for request in self._inflight_prefills:
            for namespace_id, num_blocks in self._request_remaining_blocks(
                request
            ).items():
                reservations[namespace_id] = (
                    reservations.get(namespace_id, 0) + num_blocks
                )
        return reservations

    def _import_reserved_blocks(self) -> dict[int | None, int]:
        """Bounded per-pool reservation for 0-token ``ukv_import`` admissions."""
        cap = self._import_max_reserve_blocks
        if cap == 0:
            return {}
        raw = self._inflight_prefill_reserved_blocks()
        if cap < 0:
            return raw
        return {ns: min(n, cap) for ns, n in raw.items() if n > 0}

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """
        KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            if "promote_keys" in self._post_dispatch_items:
                # The request schedules as usual; a hit on these keys by
                # another request waits until after dispatch.
                self._pending_promotions[request.request_id] = (
                    request,
                    request.num_computed_tokens,
                )
                self._defer_to_post_dispatch(
                    partial(self._register_promoted_keys, request.request_id)
                )
            else:
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

            # on a full prompt hit, we need to re-compute the last token
            # in order to be able to sample the next token
            if request.num_computed_tokens == request.num_tokens:
                request.num_computed_tokens = request.num_tokens - 1

        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _register_promoted_keys(self, request_id: str) -> None:
        """Register a promoted request's loaded keys if still pending."""
        pending = self._pending_promotions.pop(request_id, None)
        if pending is not None:
            self.kv_cache_manager.cache_blocks(*pending)

    def _defer_to_post_dispatch(
        self, work: Callable[[], None], next_dispatch: bool = False
    ) -> None:
        """Run ``work`` after the dispatch of this schedule() call's batch, or
        with ``next_dispatch`` of the next one's, and before the schedule()
        call after that starts."""
        ready = self._num_schedules + next_dispatch
        self._post_dispatch_queue.append((ready, ready + 1, work))

    def run_post_dispatch_work(self, dispatched: bool = True) -> None:
        self._run_post_dispatch_work(
            lambda ready, due: not dispatched or ready <= self._num_schedules
        )

    def _run_due_post_dispatch_work(self) -> None:
        self._run_post_dispatch_work(lambda ready, due: due <= self._num_schedules)

    def _run_post_dispatch_work(self, runnable: Callable[[int, int], bool]) -> None:
        """Run, in queue order, the queued work ``runnable(ready, due)``
        accepts; keep the rest queued."""
        queue = self._post_dispatch_queue
        kept: deque[tuple[int, int, Callable[[], None]]] = deque()
        while queue:
            item = queue.popleft()
            if runnable(item[0], item[1]):
                item[2]()
            else:
                kept.append(item)
        queue.extendleft(reversed(kept))

    @contextmanager
    def _deferring_block_returns(self) -> Iterator[None]:
        """Queue the block returns made inside until the next dispatch; the
        request bookkeeping still happens at once."""
        pool = self.kv_cache_manager.block_pool
        if "frees" not in self._post_dispatch_items or pool.free_sink is not None:
            yield
            return
        captured: list[tuple[BlockPool, list[KVCacheBlock]]] = []
        pool.capture_frees(captured)
        try:
            yield
        finally:
            pool.capture_frees(None)
            if captured:
                self._defer_to_post_dispatch(
                    partial(pool.release_captured_frees, captured),
                    next_dispatch=True,
                )

    def _finish_archive_restores(
        self,
        restores: list[tuple[Request, tuple[int, ...]]],
        finalized: tuple[Any, ...],
    ) -> None:
        """Register the keys of committed archive restores, then pin the
        finalized prefixes for export, as schedule() would have."""
        assert self.connector is not None
        for request, group_ids in restores:
            self.kv_cache_manager.restore_block_keys(request, group_ids)
        for prefix in finalized:
            self.connector.on_unified_kv_finalized(prefix)

    def _try_promote_blocked_waiting_request(self, request: Request) -> bool:
        """
        Try to promote a blocked waiting request back to schedulable states.
        """
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # Zero-token imported requests complete directly on load completion
            # without entering self.running.
            if is_unified_kv_import(request.kv_transfer_params):
                return False
            # finished_recving_kv_req_ids is populated during
            # update_from_output(), based on worker-side connector signals
            # in KVConnectorOutput.finished_recving
            if request.request_id not in self.finished_recving_kv_req_ids:
                return False
            self._update_waiting_for_remote_kv(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured_output_req = request.structured_output_request
            if not (structured_output_req and structured_output_req.grammar):
                return False
            request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            assert not request.streaming_queue
            return False

        raise AssertionError(
            "Unexpected blocked waiting status in promotion: "
            f"{request.status.name} for request {request.request_id}"
        )

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        with self._deferring_block_returns():
            self._apply_kv_xfer_finished(kv_connector_output)

    def _apply_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                if self._ukv_trace is not None:
                    self._ukv_trace.mark(req, "load_done")
            else:
                assert RequestStatus.is_finished(req.status)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            if _PREEMPT_TRACE:
                # The producer's prompt KV lives exactly until this point: the
                # consumer's read-done notification lands here and the blocks go
                # straight back to the pool. Anything the consumer needs later
                # (e.g. after a preemption) can no longer be pulled from here.
                logger.info(
                    "ukv-preempt producer_free: req=%s status=%s",
                    req_id,
                    self.requests[req_id].status,
                )
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _apply_unified_kv_swapped_block_evictions(self) -> None:
        """Evict prefix-cache keys of writeback-overwritten producer slots.

        A conservation writeback replaces one layer's slot in a producer block,
        so that group's key on the block would serve stale data on the next
        prefix hit; bundle siblings' keys on the same block stay valid. The
        engine publishes the ``(group, block)`` slots on a host-drained ring;
        overflow means some were lost, which is unrecoverable per slot and
        degrades to clearing every cached entry instead.
        """
        if self.connector is None:
            return
        take = getattr(self.connector, "take_unified_kv_swapped_blocks", None)
        if take is None:
            return
        slots, overflowed = take()
        if not slots and not overflowed:
            return
        if overflowed:
            evicted = self.kv_cache_manager.block_pool.evict_all_cached_blocks()
            logger.error(
                "Unified KV producer APC eviction ring overflowed; cleared "
                "%d cached blocks conservatively (lost writeback-swapped ids "
                "are unrecoverable)",
                evicted,
            )
        if slots:
            evicted = self.kv_cache_manager.evict_block_keys(slots)
            logger.debug(
                "Unified KV producer APC evicted %d keys of %d overwritten slots",
                evicted,
                len(slots),
            )

    def _drain_unified_kv_ctrl(self) -> bool:
        """Feed the workers' out-of-band reports to the connector.

        Returns:
            Whether any report arrived.
        """
        if self._ukv_ctrl is None:
            return False
        assert self.connector is not None
        messages = self._ukv_ctrl.drain()
        for message in messages:
            kind = message.get("kind")
            if kind == ctrl_channel.LOAD_DONE:
                self._apply_oob_load_done(message)
                continue
            if kind == ctrl_channel.PEER_FETCH_INSTALL_ACK:
                self._apply_oob_peer_fetch_install_ack(message)
                continue
            self.connector.update_connector_worker_meta(
                ctrl_channel.to_worker_metadata(message)
            )
        return bool(messages)

    def next_peer_fetch_install_oob_batch_id(self) -> int:
        self._ukv_pf_install_seq += 1
        return self._ukv_pf_install_seq

    def _apply_oob_peer_fetch_install_ack(self, message: dict[str, Any]) -> None:
        batch_id = int(message["batch_id"])
        rank = int(message["rank"])
        world = int(message["world"])
        self._ukv_pf_install_ranks.setdefault(batch_id, set()).add(rank)
        self._ukv_pf_install_world[batch_id] = world

    def wait_for_oob_peer_fetch_install_ack(
        self, batch_id: int, timeout_s: float = 2.0
    ) -> bool:
        """Wait until all workers acknowledge OOB ``CMD_PEER_FETCH_INSTALLS``."""
        if self._ukv_ctrl is None:
            return False
        expected_world = self.parallel_config.world_size
        deadline = time.monotonic() + timeout_s
        while True:
            if self._drain_unified_kv_ctrl():
                with self._deferring_block_returns():
                    self._apply_unified_kv_warm_releases()
            done_ranks = self._ukv_pf_install_ranks.get(batch_id)
            target = self._ukv_pf_install_world.get(batch_id, expected_world)
            if done_ranks is not None and len(done_ranks) >= target:
                self._ukv_pf_install_ranks.pop(batch_id, None)
                self._ukv_pf_install_world.pop(batch_id, None)
                return True
            if time.monotonic() >= deadline:
                logger.warning(
                    "Timed out after %.2fs waiting for OOB PEER_FETCH_INSTALL_ACK "
                    "(batch=%d, got=%s/%d)",
                    timeout_s,
                    batch_id,
                    sorted(done_ranks) if done_ranks else [],
                    target,
                )
                self._ukv_pf_install_ranks.pop(batch_id, None)
                self._ukv_pf_install_world.pop(batch_id, None)
                return False
            time.sleep(0.0001)

    def _admit_waiting_imports(self, request_error_ids: list[str]) -> int:
        """Admit waiting ``ukv_import`` requests bypassing compute-bound items."""
        if self.connector is None or not (self.waiting or self.skipped_waiting):
            return 0
        candidates: list[tuple[Request, Any]] = []
        for q in (self.skipped_waiting, self.waiting):
            for req in list(q):
                if (
                    req.status == RequestStatus.WAITING
                    and req.num_computed_tokens == 0
                    and is_unified_kv_import(req.kv_transfer_params)
                ):
                    candidates.append((req, q))
        if not candidates:
            return 0
        admitted_from_waiting: list[Request] = []
        admitted_from_skipped: list[Request] = []
        empty_blocks = self.kv_cache_manager.empty_kv_cache_blocks
        for request, src_q in candidates:
            if self._reject_invalid_unified_kv_import(request, request_error_ids):
                continue
            if (
                self._leash_ledger is not None
                and not self._leash_ledger.can_admit_lent(
                    request.request_id, request.num_prompt_tokens
                )
            ):
                continue
            ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
                request, 0
            )
            if not load_kv_async or ext_tokens <= 0:
                continue
            reserved = self._import_reserved_blocks()
            try:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    0,
                    num_new_computed_tokens=0,
                    new_computed_blocks=empty_blocks,
                    num_lookahead_tokens=0,
                    num_external_computed_tokens=ext_tokens,
                    delay_cache_blocks=True,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    reserved_blocks=reserved,
                    has_scheduled_reqs=False,
                    raise_on_permanent_failure=True,
                )
            except KVCacheRequestUnschedulableError as error:
                self._finish_admission_error(request, error, request_error_ids)
                continue
            if new_blocks is None:
                continue
            self.connector.update_state_after_alloc(
                request,
                self.kv_cache_manager.get_blocks(request.request_id),
                ext_tokens,
            )
            if self._leash_ledger is not None:
                self._leash_ledger.try_admit_lent(
                    request.request_id, request.num_prompt_tokens
                )
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
            request.num_computed_tokens = ext_tokens
            self._inflight_prefills.add(request)
            if src_q is self.waiting:
                admitted_from_waiting.append(request)
            else:
                admitted_from_skipped.append(request)
        if admitted_from_waiting:
            self.waiting.remove_requests(admitted_from_waiting)
            for req in reversed(admitted_from_waiting):
                self.skipped_waiting.prepend_request(req)
        return len(admitted_from_waiting) + len(admitted_from_skipped)

    def admit_oob_waiting_imports(self) -> dict[int, EngineCoreOutputs] | None:
        """Mid-step admission & OOB dispatch of waiting ``ukv_import`` requests."""
        if (
            self._ukv_cmd is None
            or self.connector is None
            or not (self.waiting or self.skipped_waiting)
        ):
            return None
        if self._drain_unified_kv_ctrl():
            with self._deferring_block_returns():
                self._apply_unified_kv_warm_releases()
        err_ids: list[str] = []
        admitted_count = self._admit_waiting_imports(err_ids)
        if admitted_count > 0:
            pop_imports = getattr(self.connector, "pop_pending_oob_import_reads", None)
            oob_imports = pop_imports() if pop_imports is not None else None
            if oob_imports is not None:
                self._ukv_cmd.publish(ctrl_channel.CMD_NIXL_IMPORT_READS, oob_imports)
        if not err_ids:
            return None
        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        for req_id in err_ids:
            err_req = self._pending_request_errors.pop(req_id, None)
            if err_req is not None:
                outputs[err_req.client_index].append(
                    EngineCoreOutput(
                        request_id=err_req.request_id,
                        new_token_ids=[],
                        finish_reason=err_req.get_finished_reason(),
                        stop_reason=err_req.stop_reason,
                        events=err_req.take_events(),
                        trace_headers=err_req.trace_headers,
                    )
                )
        return (
            {idx: EngineCoreOutputs(outputs=outs) for idx, outs in outputs.items()}
            if outputs
            else None
        )

    def _complete_zero_token_import(self, req: Request) -> EngineCoreOutput:
        """Finalize an imported request with 0 forward tokens and return handoff."""
        req_id = req.request_id
        self.skipped_waiting.remove_requests([req])
        self._inflight_prefills.discard(req)
        if req_id in self.failed_recving_kv_req_ids:
            self.failed_recving_kv_req_ids.discard(req_id)
            req.status = RequestStatus.FINISHED_ERROR
            self._free_request(req)
            return EngineCoreOutput(
                request_id=req_id,
                new_token_ids=[],
                finish_reason=req.get_finished_reason(),
                stop_reason=req.stop_reason,
                events=req.take_events(),
                trace_headers=req.trace_headers,
            )
        req.append_output_token_ids(0)
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        kv_transfer_params = self._free_request(req)
        logger.debug(
            "UKV zero-token import completed: request=%s prompt=%d status=%s",
            req_id,
            req.num_prompt_tokens,
            req.status.name,
        )
        return EngineCoreOutput(
            request_id=req_id,
            new_token_ids=[0] if req.status != RequestStatus.FINISHED_ERROR else [],
            finish_reason=req.get_finished_reason(),
            stop_reason=req.stop_reason,
            kv_transfer_params=kv_transfer_params,
            events=req.take_events(),
            trace_headers=req.trace_headers,
        )

    def _complete_ready_zero_token_imports(
        self, outputs: dict[int, list[EngineCoreOutput]]
    ) -> int:
        """Complete all ``ukv_import`` requests in ``finished_recving_kv_req_ids``."""
        if not self.finished_recving_kv_req_ids:
            return 0
        done_count = 0
        for req_id in list(self.finished_recving_kv_req_ids):
            req = self.requests.get(req_id)
            if req is None or not is_unified_kv_import(req.kv_transfer_params):
                continue
            self.finished_recving_kv_req_ids.discard(req_id)
            if req.is_finished():
                continue
            out = self._complete_zero_token_import(req)
            outputs[req.client_index].append(out)
            done_count += 1
        return done_count

    def drain_oob_completed_imports(self) -> dict[int, EngineCoreOutputs] | None:
        """Mid-step harvest of OOB-completed ``ukv_import`` requests."""
        if self._ukv_ctrl is not None and self._drain_unified_kv_ctrl():
            with self._deferring_block_returns():
                self._apply_unified_kv_warm_releases()
        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        err_ids = getattr(self, "_oob_load_error_ids", None)
        if err_ids:
            for req_id in list(err_ids):
                err_req = self._pending_request_errors.get(req_id)
                if err_req is not None and is_unified_kv_import(
                    err_req.kv_transfer_params
                ):
                    err_ids.remove(req_id)
                    self._pending_request_errors.pop(req_id, None)
                    outputs[err_req.client_index].append(
                        EngineCoreOutput(
                            request_id=err_req.request_id,
                            new_token_ids=[],
                            finish_reason=err_req.get_finished_reason(),
                            stop_reason=err_req.stop_reason,
                            events=err_req.take_events(),
                            trace_headers=err_req.trace_headers,
                        )
                    )
        self._complete_ready_zero_token_imports(outputs)
        if not outputs:
            return None
        result = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }
        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            for client_index, finished_set in finished_req_ids.items():
                if finished_set and client_index in result:
                    result[client_index].finished_requests = finished_set.copy()
                    finished_set.clear()
        return result

    def _apply_oob_load_done(self, message: dict[str, Any]) -> None:
        req_id = str(message["req_id"])
        rank = int(message["rank"])
        world = int(message["world"])
        invalid = message.get("invalid_block_ids") or ()
        if self._ukv_load_ranks is None:
            self._ukv_load_ranks = {}
        if self._ukv_load_invalid_blocks is None:
            self._ukv_load_invalid_blocks = {}
        ranks = self._ukv_load_ranks.setdefault(req_id, set())
        ranks.add(rank)
        if invalid:
            self._ukv_load_invalid_blocks.setdefault(req_id, set()).update(
                int(b) for b in invalid
            )
        if len(ranks) < world:
            return
        self._ukv_load_ranks.pop(req_id, None)
        bad_blocks = self._ukv_load_invalid_blocks.pop(req_id, None)
        req = self.requests.get(req_id)
        if req is None:
            return
        if bad_blocks and req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            if is_unified_kv_import(req.kv_transfer_params):
                self._pending_request_errors[req_id] = req
                err_list = getattr(self, "_oob_load_error_ids", None)
                if err_list is None:
                    err_list = self._oob_load_error_ids = []
                err_list.append(req_id)
                self.finish_requests([req_id], RequestStatus.FINISHED_ERROR)
                return
            failed = self._handle_invalid_blocks(bad_blocks, {})
            if failed and not self.recompute_kv_load_failures:
                for fid in failed:
                    freq = self.requests.get(fid)
                    if freq is not None and not freq.is_finished():
                        self._pending_request_errors[fid] = freq
                        err_list = getattr(self, "_oob_load_error_ids", None)
                        if err_list is None:
                            err_list = self._oob_load_error_ids = []
                        err_list.append(fid)
                self.finish_requests(failed, RequestStatus.FINISHED_ERROR)
                return
        if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            self.finished_recving_kv_req_ids.add(req_id)
            if self._ukv_trace is not None:
                self._ukv_trace.mark(req, "load_done")
        elif RequestStatus.is_finished(req.status):
            with self._deferring_block_returns():
                self._free_blocks(req)

    def _apply_unified_kv_warm_releases(self) -> None:
        """Release initial-transfer blocks after all producer ranks ACK."""
        if self.connector is None:
            return
        take = getattr(self.connector, "take_unified_kv_warm_releases", None)
        if take is None:
            return
        for release in take():
            request = self.requests.get(release.request_id)
            if request is None or (
                request.request_generation != release.request_generation
            ):
                self._record_unified_kv_admission_rejection("stale_generation")
                continue
            get_handoff = getattr(
                self.connector, "get_unified_kv_producer_handoff", None
            )
            handoff = (
                get_handoff(request.request_id) if get_handoff is not None else None
            )
            if handoff is None:
                handoff = get_unified_kv_request_handoff(
                    request.kv_transfer_params,
                    request_id=request.request_id,
                )
            if handoff is None or handoff.handoff_epoch != release.handoff_epoch:
                self._record_unified_kv_admission_rejection("stale_generation")
                continue
            pages_by_group = {
                int(group_id): tuple(page_ids)
                for group_id, page_ids in release.pages_by_group.items()
            }
            decode_owned_pages_by_group = {
                int(group_id): tuple(page_ids)
                for group_id, page_ids in (
                    release.decode_owned_pages_by_group or {}
                ).items()
            }
            # The row marks are already published, so a release naming pages
            # outside the negotiated warm set would free blocks the consumer
            # never proved it owns. Cross-check against the preserved handoff
            # before touching the allocator.
            groups = self.kv_cache_config.kv_cache_groups
            warm_ok = True
            for group_id, page_ids in pages_by_group.items():
                if group_id < 0 or group_id >= len(groups):
                    warm_ok = False
                    break
                group_layers = groups[group_id].layer_names
                modes = {
                    handoff.transfer_mode_by_layer[layer_name]
                    for layer_name in group_layers
                    if layer_name in handoff.transfer_mode_by_layer
                }
                if len(modes) != 1 or any(
                    layer_name not in handoff.warm_pages_by_layer
                    for layer_name in group_layers
                ):
                    warm_pages: set[int] = set()
                    for layer_name in group_layers:
                        layer_warm = handoff.warm_pages_by_layer.get(layer_name)
                        if layer_warm is None:
                            warm_ok = False
                            break
                        warm_pages.update(layer_warm)
                    if not warm_ok or not set(page_ids) <= warm_pages:
                        warm_ok = False
                        break
                    modes = {
                        handoff.transfer_mode_by_layer[layer_name]
                        for layer_name in group_layers
                    }
                else:
                    mode = next(iter(modes))
                    rep_layer = group_layers[0]
                    rep_warm = handoff.warm_pages_by_layer[rep_layer]
                    if mode == "full" and len(
                        rep_warm
                    ) == handoff.logical_page_count_by_layer.get(rep_layer, -1):
                        n_pages = len(rep_warm)
                        if page_ids and (min(page_ids) < 0 or max(page_ids) >= n_pages):
                            warm_ok = False
                            break
                    elif len(group_layers) == 1:
                        warm_set = set(rep_warm)
                        if not set(page_ids) <= warm_set:
                            warm_ok = False
                            break
                    else:
                        warm_pages = set()
                        for layer_name in group_layers:
                            warm_pages.update(handoff.warm_pages_by_layer[layer_name])
                        if not set(page_ids) <= warm_pages:
                            warm_ok = False
                            break
                owned_pages = decode_owned_pages_by_group.get(group_id, ())
                if "partial" in modes:
                    if owned_pages != page_ids and set(owned_pages) != set(page_ids):
                        warm_ok = False
                        break
                elif owned_pages:
                    warm_ok = False
                    break
            if not warm_ok:
                self._record_unified_kv_admission_rejection("warm_set_mismatch")
                continue
            released_pages = self.kv_cache_manager.release_unified_kv_pages(
                request.request_id,
                pages_by_group,
            )
            if self._c4a_permute_enabled:
                managers = self.kv_cache_manager.coordinator.single_type_managers
                pending = self.kv_cache_manager.block_pool.pending_free_refs
                C4A_PERMUTATION_STATS.released_blocks += len(
                    {
                        block.block_id
                        for group_id, blocks in released_pages.items()
                        if managers[group_id].bundle_allocator is not None
                        for block in blocks
                        if not block.is_null
                        and block.ref_cnt - pending.get(id(block), 0) == 0
                    }
                )
            released_recycled = (
                self.kv_cache_manager.release_producer_prefill_recycled_blocks(
                    request.request_id
                )
            )
            if self._ukv_trace is not None:
                self._ukv_trace.mark(request, "warm_release")
            logger.debug(
                "Unified KV initial handoff released producer blocks for %s: "
                "pages=%s recycled=%s",
                request.request_id,
                {group_id: len(blocks) for group_id, blocks in released_pages.items()},
                {
                    group_id: len(blocks)
                    for group_id, blocks in released_recycled.items()
                },
            )

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            all_group_blocks = self.kv_cache_manager.get_block_ids(req_id)
            if not all_group_blocks:
                continue
            req_block_ids = all_group_blocks[0]
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.skipped_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
