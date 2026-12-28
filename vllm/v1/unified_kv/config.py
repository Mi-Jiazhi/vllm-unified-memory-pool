# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration helpers for generic Unified KV."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from vllm.logger import init_logger
from vllm.v1.unified_kv.warm_pages import (
    UnifiedKVWarmPolicy,
    proportional_page_budget,
)

logger = init_logger(__name__)

UnifiedKVRole = Literal["auto", "producer", "consumer"]
UnifiedKVPagePlacement = Literal["scheduler", "worker"]
UnifiedKVCSAStoragePageSize = Literal[16, 32, 64]
UnifiedKVEvictionPolicy = Literal["lru", "hot"]
UnifiedKVHotThresholdMode = Literal["none", "relative", "absolute"]
UnifiedKVTokenBufferPolicy = Literal["lru", "lrfu"]
UnifiedKVTokenBufferFill = Literal["auto", "inline", "stream", "merged"]
UnifiedKVStagingAddressing = Literal["auto", "page", "token"]

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", ""}
_WARM_POLICIES = {"all", "stride", "recent", "score_topk"}
_ROLES = {"auto", "producer", "consumer"}
_PAGE_PLACEMENTS = {"scheduler", "worker"}
_EVICTION_POLICIES = {"lru", "hot"}
_HOT_THRESHOLD_MODES = {"none", "relative", "absolute"}
_TOKEN_BUFFER_POLICIES = {"lru", "lrfu"}
_TOKEN_BUFFER_FILLS = {"auto", "inline", "stream", "merged"}
_STAGING_ADDRESSINGS = {"auto", "page", "token"}
# The producer's peer-fetch copy engine (see peer_fetch._resolve_copy_mode).
_DEFAULT_PEER_FETCH_COPY_MODE = 9
_STORE_GENERATED = {"auto", "0", "1"}
_EARLY_PEER_FETCH_INSTALLS = {"0", "shadow", "1"}
# UNIFIED_KV_POST_DISPATCH items: keys of promoted loaded requests, archive
# key restores with their finalize pins, and block releases of finished
# transfers / warm releases.
POST_DISPATCH_ITEMS = frozenset(
    {
        "promote_keys",
        "restore_keys",
        "frees",
        "swap_block_keys",
        "evict_c4a_keys",
    }
)
_C4A_PERMUTE_KEYS_MODES = {"swap", "evict", "auto"}
STORE_EXPORT_TAIL_INTERVAL = 4096
# The detect kernel stages one request-layer directory in shared memory.
_TOKEN_BUFFER_MAX_SLOTS = 1024
_CSA_STORAGE_PAGE_SIZES = {16, 32, 64}
# Per-event partitions the worker staging workspace is multi-buffered into. A
# layer's event only waits for the event N layers back -- the previous user of
# the same partition -- so this bounds how far the model thread can run ahead
# of the admission copies, and that lead is what hides the next step's host
# prep behind the GPU. On the decode trace workload (1-4 running) 4 -> 8 took
# the TPOT median from 19.7 to 18.6 ms and the GPU idle between steps from 2.9
# to 2.4 ms; 6 landed in between. (An older bs=16 series, bound elsewhere on
# the host, had 3-8 level with 4, and 2 -> 4 at 28.7 -> 22.1 ms.) Arena bytes
# scale linearly with this -- 8 x 612 MiB page-addressed, 8 x 43 MiB
# token-addressed per GPU on DeepSeek V4 Flash TP4 at max_num_seqs=128 -- and
# estimate_csa_staging_reserved_bytes must be told the same number or the
# reservation under-counts.
_DEFAULT_STAGING_PARTITIONS = 8
# Equal partitions the worker workspace is split into. The arena still holds
# UNIFIED_KV_STAGING_PARTITIONS worst-case events, but a sparse MLA fetch
# claims only the partitions its step's miss-page bound needs, so a smaller
# step keeps more layers in flight in the same memory. 0 = auto: two per event
# for the DeepSeek V3.2 sparse MLA decoder, one per event otherwise. On REAP
# ctx 4096, 16 against 8 took ITL from 40.80 to 40.02 ms at bs 16 and from
# 54.24 to 52.72 ms at bs 32.
_DEFAULT_STAGING_UNITS = 0
_DEFAULT_RETAINED_PAGE_BUDGET = 0
_DEFAULT_RETAINED_TTL_EVENTS = 0
_DEFAULT_REPLACEMENT_ENABLED = False
_DEFAULT_REPLACEMENT_SCRATCH_PAGES = 0
# Per-layer swaps per step, below the 512-entry descriptor ABI ceiling
# (UKV_WRITEBACK_MAX_ENTRIES). 32 refused ~92% of the hot policy's ~424
# planned swaps per layer-step at bs=128. The producer applies entries
# serially, so every accepted entry adds producer writeback time.
_DEFAULT_WRITEBACK_ENTRIES_PER_DESC = 300
# Writeback defaults follow per-layer slot semantics: one descriptor slot
# per CSA layer (negotiated ordinals are 0..20 for DSV4's 21 CSA layers; 24
# leaves margin), with the per-layer drain barrier bounding each layer to at
# most one in-flight batch of `entries_per_desc` pages — hence the scratch
# sizing of slots * entries.
_DEFAULT_WRITEBACK_DESCRIPTOR_SLOTS = 24
_DEFAULT_WRITEBACK_SCRATCH_PAGES = 24 * _DEFAULT_WRITEBACK_ENTRIES_PER_DESC
# Producer-APC eviction ring entries (int32) per producer rank. The host drains
# it once per producer step while consumer writebacks keep landing: 21 layers
# x 300 entries per decode step is ~50K entries/s, and loaded producer steps
# take seconds. 2^18 overflowed every few minutes on AgentX p128 (each overflow
# clears the whole producer prefix cache); 2^23 (32 MiB) covers minutes.
_DEFAULT_SWAPPED_RING_CAPACITY = 1 << 23


def _get(env: Mapping[str, str], name: str, default: str) -> str:
    return env.get(name, default).strip()


def _parse_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = _get(env, name, "1" if default else "0").lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}: {raw!r}. Expected one of "
        "0, 1, false, true, no, yes, off, on."
    )


def _parse_optional_bool(
    env: Mapping[str, str], name: str, default: bool | None = None
) -> bool | None:
    """Parse a tri-state boolean: unset -> default, else a strict bool."""
    raw = env.get(name, "").strip().lower()
    if raw == "":
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}: {raw!r}. Expected one of "
        "0, 1, false, true, no, yes, off, on."
    )


def _parse_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = _get(env, name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}.") from exc


def _parse_nonnegative_int(
    env: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    value = _parse_int(env, name, default)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


def _parse_positive_int(
    env: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    value = _parse_nonnegative_int(env, name, default)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return value


def _parse_policy(env: Mapping[str, str]) -> UnifiedKVWarmPolicy:
    raw = _get(env, "UNIFIED_KV_WARM_POLICY", "all").lower()
    if raw not in _WARM_POLICIES:
        raise ValueError(
            f"Invalid UNIFIED_KV_WARM_POLICY={raw!r}. Expected one of: "
            "all, stride, recent, score_topk."
        )
    return raw  # type: ignore[return-value]


def _parse_role(env: Mapping[str, str]) -> UnifiedKVRole:
    raw = _get(env, "UNIFIED_KV_ROLE", "auto").lower()
    if raw not in _ROLES:
        raise ValueError(
            f"Invalid UNIFIED_KV_ROLE={raw!r}. Expected one of: "
            "auto, producer, consumer."
        )
    return raw  # type: ignore[return-value]


def _parse_page_placement(env: Mapping[str, str]) -> UnifiedKVPagePlacement:
    raw = _get(env, "UNIFIED_KV_PAGE_PLACEMENT", "scheduler").lower()
    if raw not in _PAGE_PLACEMENTS:
        raise ValueError(
            f"Invalid UNIFIED_KV_PAGE_PLACEMENT={raw!r}. Expected scheduler or worker."
        )
    return raw  # type: ignore[return-value]


def _parse_ratio(env: Mapping[str, str]) -> float:
    """Parse the warm-page ratio; -1 selects the legacy fixed budget."""
    raw = _get(env, "UNIFIED_KV_RESIDENT_PAGE_RATIO", "0.4")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid floating-point value for UNIFIED_KV_RESIDENT_PAGE_RATIO: {raw!r}."
        ) from exc
    if value != -1 and not 0.0 < value <= 1.0:
        raise ValueError(
            "UNIFIED_KV_RESIDENT_PAGE_RATIO must be in (0, 1], or -1 for the "
            f"legacy fixed page budget, got {value}."
        )
    return value


def _parse_choice(
    env: Mapping[str, str], name: str, default: str, choices: set[str]
) -> str:
    raw = _get(env, name, default).lower()
    if raw not in choices:
        raise ValueError(
            f"Invalid {name}={raw!r}. Expected one of: {', '.join(sorted(choices))}."
        )
    return raw


def _parse_set(env: Mapping[str, str], name: str) -> frozenset[str]:
    return frozenset(
        item.strip().lower() for item in _get(env, name, "").split(",") if item.strip()
    )


def _parse_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = _get(env, name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid floating-point value for {name}: {raw!r}.") from exc


def _parse_csa_storage_page_size(
    env: Mapping[str, str],
) -> UnifiedKVCSAStoragePageSize:
    value = _parse_positive_int(
        env,
        "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE",
        64,
    )
    if value not in _CSA_STORAGE_PAGE_SIZES:
        raise ValueError(
            "Invalid UNIFIED_KV_CSA_STORAGE_PAGE_SIZE="
            f"{value!r}. Expected one of: 16, 32, 64."
        )
    return cast(UnifiedKVCSAStoragePageSize, value)


@dataclass(frozen=True, kw_only=True)
class UnifiedKVConfig:
    """Parsed generic Unified KV runtime configuration."""

    enabled: bool = False
    role: UnifiedKVRole = "auto"
    page_placement: UnifiedKVPagePlacement = "scheduler"
    resident_page_ratio: float = 0.4
    warm_policy: UnifiedKVWarmPolicy = "all"
    warm_page_budget: int = 0
    stride: int = 1
    dry_run: bool = False
    allow_remote_blocks: bool = False
    require_handoff: bool = False
    csa_storage_page_size: UnifiedKVCSAStoragePageSize = 64
    # Byte cap on one staging partition; None sizes it to the decode rows
    # (staging_max_decode_rows). A cap below that fails startup.
    staging_max_bytes: int | None = None
    staging_partitions: int = _DEFAULT_STAGING_PARTITIONS
    staging_units: int = _DEFAULT_STAGING_UNITS
    retained_page_budget: int = _DEFAULT_RETAINED_PAGE_BUDGET
    retained_ttl_events: int = _DEFAULT_RETAINED_TTL_EVENTS
    replacement_enabled: bool = _DEFAULT_REPLACEMENT_ENABLED
    replacement_scratch_pages: int = _DEFAULT_REPLACEMENT_SCRATCH_PAGES
    peer_fetch_enabled: bool = False
    peer_fetch_use_tma: bool | None = True
    record_runtime_metrics: bool = False
    worker_placement_fast_path: bool = True
    # When true, the unified-KV host work lives behind an unconditional
    # eager break at forward_mqa, so decode keeps FULL_AND_PIECEWISE capture
    # instead of being downgraded to PIECEWISE.
    full_cudagraph_decode: bool = True
    conserve_pool: bool = True
    # Byte cap on the producer's row-metadata arena, which holds one chunk per
    # installed request sized for max_model_len; a full arena fails the
    # handoff and the engine. None sizes it to the producer's request table
    # (a fixed 64 MiB held only 97 requests at 256K); 0 leaves it uncapped.
    row_metadata_max_bytes: int | None = None
    writeback_descriptor_slots: int = _DEFAULT_WRITEBACK_DESCRIPTOR_SLOTS
    writeback_scratch_pages: int = _DEFAULT_WRITEBACK_SCRATCH_PAGES
    writeback_entries_per_desc: int = _DEFAULT_WRITEBACK_ENTRIES_PER_DESC
    warm_release_timeout_ms: int = 5000
    writeback_drain_timeout_ms: int = 2000
    # Decode requests the staging arena must cover in one layer event; 0 = the
    # largest decode batch the scheduler may admit (see
    # resolve_staging_decode_rows). The step's eligibility bound sums each
    # real request's own pages or rows, so CUDA graph padding costs nothing.
    staging_max_decode_rows: int = 0
    # How a fetch's staged rows are addressed. "page": every miss page owns a
    # staging slot, so the arena is sized by the miss-page bound. "token"
    # (copy_mode 9 only): the whole pages own a slot each and every other
    # page's selected rows pack after them, so the arena is sized by the
    # selected-row bound, about topk + 15 * hot_max_swaps rows per request
    # instead of topk pages. "auto": each consumer worker resolves it once
    # from its KV cache specs (resolve_staging_addressing): token for DeepSeek
    # V4 when the prerequisites hold, else page.
    staging_addressing: UnifiedKVStagingAddressing = "auto"
    peer_fetch_copy_mode: int = _DEFAULT_PEER_FETCH_COPY_MODE
    # Universal block layout: partial-residency CSA layers move out of the
    # main packed region into their own region, so a block carries either the
    # main slots or the CSA slots but never both. Their blocks then come from
    # one shared id space via the bundle allocator, which is what makes the
    # two regions safe to overlap. Set UNIFIED_KV_C4A_BUNDLE_LAYOUT=0 to fall
    # back to the per-layer namespace layout.
    c4a_bundle_layout: bool = True
    # Under pipeline parallelism, split every bounded-window group stage by
    # stage so each group holds a share of every stage's layers and no stage
    # widens the block past its own prompt-scaled regions. Changes the group
    # structure, so producer and consumer must set it alike.
    pp_balanced_window_groups: bool = False
    # Unified KV uses split regions and bundle allocation on both roles by
    # default. Producer-side halves remain separately switchable for diagnosis.
    producer_region_split: bool = True
    producer_bundle_alloc: bool = True
    # Regroup each producer request's private C4A pages by layer before its
    # block ids are published: cold pages move to the leading bundle blocks
    # and warm pages to the trailing ones, so the initial warm release frees
    # whole bundle blocks. Effective only under use_producer_c4a_permutation.
    producer_c4a_permute: bool = False
    # Prefix-cache key maintenance when producer_c4a_permute settles:
    # "swap": swap per-layer keys to follow permuted slots;
    # "evict": evict private C4A keys instead of swapping (fast when local APC
    # hit rate is negligible because Mooncake Store serves prefix reuse);
    # "auto": evict when external store export is active, else swap.
    c4a_permute_keys: str = "swap"
    # Producer-side APC: allow the native prefix cache to run on the producer
    # (prefill) engine in unified KV P/D mode. Gates every producer-APC
    # behavior: the conservation prefix-caching rejection is waived, and
    # producer window recycling yields to the APC free-queue semantics.
    producer_apc: bool = False
    # Capacity of the eviction ring through which the producer learns which
    # cached slots consumer writebacks overwrote; a power of two up to 2^31.
    swapped_ring_capacity: int = _DEFAULT_SWAPPED_RING_CAPACITY
    # Soft cap on prefix-cache residency as a fraction of the pool's blocks:
    # registrations beyond the cap evict the oldest cached free blocks first.
    # 0 = unlimited (native APC behavior). Allocation pressure always wins —
    # this only bounds what registration retains, never blocks allocation.
    prefix_cache_ratio: float = 0.0
    # Decode→producer KV archival on request completion: copies the resident
    # generated-token KV back and registers it in the producer prefix cache.
    # Both engines must enable it; correctness never depends on success.
    archive_enabled: bool = False
    archive_timeout_s: float = 3.0
    archive_max_inflight: int = 1
    archive_max_blocks: int = 8192
    # Worker page replacement. "lru" is the recency planner; "hot" scores each
    # page with a decayed count of top-k tokens landing in it and swaps the
    # hottest staged miss pages against the coldest resident pages.
    eviction_policy: UnifiedKVEvictionPolicy = "lru"
    # Whether UNIFIED_KV_EVICTION_POLICY was set. Auto staging addressing
    # switches an unset policy to hot, which token addressing needs.
    eviction_policy_explicit: bool = False
    hot_decay: float = 0.7
    # Per request, per layer, per step; 0 = unlimited.
    hot_max_swaps: int = 4
    hot_threshold_mode: UnifiedKVHotThresholdMode = "relative"
    # relative: incoming score >= threshold * victim score;
    # absolute: incoming score >= threshold.
    hot_threshold: float = 1.5
    # Pages read by the current step may be evicted; their install then waits
    # for the layer's attention instead of only the fetch.
    hot_evict_selected: bool = True
    # Token-granular miss buffer: per request and CSA layer, this many slots
    # cache the selected tokens of non-resident pages, so a page whose
    # selected tokens are all buffered is not fetched. 0 disables it. Only a
    # consumer uses it; the producer parses the same environment and ignores it.
    token_buffer_slots: int = 0
    token_buffer_policy: UnifiedKVTokenBufferPolicy = "lru"
    # lrfu: an entry's score is sum(decay ** (now - t)) over its hits.
    token_buffer_decay: float = 0.7
    # Decode batches smaller than this skip buffer lookups and fills. Their
    # cost is per layer and nearly batch-independent, while the fetch wait it
    # removes only reaches the critical path at larger batches. The directory
    # stays valid while skipped.
    token_buffer_min_batch: int = 0
    # Where each CSA layer's fill runs (the last layer always fills inline):
    # inline: on the compute stream right after the layer's remote pass;
    # stream: on a side stream the next CSA layer joins (overlaps o_proj/MoE);
    # merged: deferred into the next CSA layer's detect launch, so the two
    # latency-bound passes share one launch and the SMs.
    # auto: stream for one-row-per-token layouts (DeepSeek V3.2 / GLM-5),
    # inline for DeepSeek V4.
    token_buffer_fill: UnifiedKVTokenBufferFill = "auto"
    # Conservation restore on request completion: before the producer frees a
    # request, copy each full prompt page that consumer writebacks displaced
    # back into its home slot and re-register its prefix-cache keys. Rides
    # the archive transport. When UNIFIED_KV_APC_RESTORE is unset, consumers
    # enable it and producers enable it with producer APC; a consumer starts
    # one only for requests whose producer reported that it serves restores.
    apc_restore: bool = False
    apc_restore_max_inflight: int = 64
    # A restore spans several producer steps, which take ~1s each under
    # prefill load; it runs after the response, so it may wait that long.
    apc_restore_timeout_s: float = 10.0
    # Restores also build prefixes for an external store: the producer
    # advertises it per request; the consumer keeps the window tails of the
    # latest generated boundary and offers the pages the producer may lack.
    store_export: bool = False
    # Whether a store export includes generated tokens: "auto" follows the
    # request's ukv_store_generated flag, else the prompt's chat template end.
    store_generated: str = "auto"
    # A generated export shares the original's prompt pages instead of
    # copying them. A copy allocates the whole prompt again during the
    # restore: more producer work, and under memory pressure it evicts the
    # prompt blocks other requests released at their handoff.
    store_export_share: bool = True
    # A store-exporting producer caches window tails only at replay
    # boundaries and every STORE_EXPORT_TAIL_INTERVAL tokens unless
    # VLLM_PREFIX_CACHE_RETENTION_INTERVAL is set. A prefill step transiently
    # takes about half the pool for the small-block window groups; dense tails
    # (one per aligned boundary of every prompt) fill the free queue, so every
    # step evicts the oldest cached blocks: the prompt boundary tails other
    # requests released at their handoff.
    store_export_sparse_tails: bool = True
    # How many trailing retention segments' checkpoint tails an export pins
    # best-effort on top of the replay boundary; < 0 exports every one.
    store_export_tail_segments: int = 2
    # Export each prompt to the store at its handoff instead of after the
    # restore: the producer withholds the consumer's owner binding (and so
    # every writeback) on each rank until that rank's copy has read the pages.
    # When UNIFIED_KV_STORE_EXPORT_AT_HANDOFF is unset, a producer enables it
    # whenever its requirements hold; a consumer then skips the restores that
    # would carry nothing past the stored prompt.
    store_export_at_handoff: bool = False
    # Pin each checkpoint tail of the window and state groups in the step
    # that computes it, and export it to the store right away: a tail is
    # freed as soon as the window slides past it, long before the handoff.
    # When UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE is unset, a producer
    # enables it whenever its requirements hold.
    store_checkpoint_step_write: bool = False
    # Fuse for a handoff export that never starts: past it, the binding is
    # released and the export dropped. Must stay below the consumer's 300 s
    # owner-binding deadline.
    store_export_gate_expect_timeout_s: float = 60.0
    # Producer page-table rows (and handoff-export holds) ride the metadata
    # of the step that runs a request's final prefill chunk, instead of a
    # blocking collective_rpc after its handoff. "shadow" sends both and
    # only counts where the early rows and export predictions differ.
    early_peer_fetch_install: str = "0"
    # Collect finished store loads once more at the end of each step, so a
    # load issued at the step's checkpoint reports with that step's output.
    late_recv_poll: bool = False
    # How long an empty step waits for the store loads it issued itself.
    empty_step_load_wait_ms: int = 500
    # Take the oldest in-flight step's output before scheduling the next one
    # while a load is in flight and the next step would not fill its budget.
    drain_before_schedule: bool = False
    # Once a step's token budget is spent, keep admitting async store loads
    # (they take no budget) while the work known for this many next steps
    # falls short of filling them. 0 disables.
    load_lookahead_steps: int = 0
    # Free blocks such a load must leave in the main block pool.
    load_lookahead_min_free_blocks: int = 4096
    # Such loads may also be admitted behind a new prompt that needs compute
    # (it keeps its place for the next step's budget) instead of stopping at it.
    load_lookahead_past_compute: bool = False
    # A prefill chunk that does not fit the free blocks is cut to the largest
    # chunk that does (at least FIT_CHUNK_MIN_TOKENS) instead of being skipped,
    # or, for a running request, instead of preempting.
    fit_chunks_to_kv: bool = False
    # Consumer: a request holding a handoff that has to be preempted finishes
    # as aborted with stop_reason PREEMPTED_STOP_REASON instead of going back
    # to the waiting queue, so the client can resubmit the rest to the producer.
    preempt_resubmit: bool = True
    # Consumer, testing only: every this many schedule() calls, finish one
    # decoding request that holds a handoff as preempted. 0 disables.
    debug_preempt_every: int = 0
    # Defaults for the Mooncake store connector's lookup_async /
    # lookup_prefetch / lookup_refresh_s (kv_connector_extra_config wins):
    # skip a request whose store lookup is in flight instead of blocking the
    # scheduler on it; look each request up on arrival and keep the result
    # until it is admitted; refresh a kept result read past this age.
    store_lookup_async: bool = False
    store_lookup_prefetch: bool = False
    store_lookup_refresh_s: float = 10.0
    # Producer bookkeeping moved after the next batch's dispatch (see
    # POST_DISPATCH_ITEMS); each item is opt-in.
    post_dispatch: frozenset[str] = frozenset()
    # With pipeline parallelism, commit the block tables on a side stream
    # during the wait for the peer stage instead of behind it. When
    # UNIFIED_KV_ASYNC_TABLE_COMMIT is unset, a consumer enables it.
    async_table_commit: bool = False
    # Only the producer's copy-engine child needs MPS; a consumer drops the
    # inherited MPS client variables before spawning its workers unless
    # UNIFIED_KV_CONSUMER_MPS=1.
    consumer_mps: bool = False
    # Route 2: Hopper NVLS hardware multicast fan-out (1 Prefill → K Decode TP).
    # Off by default; see pd_dsv4_run/PLAN_nvls_multicast_peer_fetch.md.
    nvls_multicast: bool = False
    # Persistent CTAs for the NVLS aggregated kernel (Stage B target: 3–4).
    nvls_persistent_ctas: int = 3
    # Gather window before falling back from multicast to per-TP unicast.
    nvls_gather_grace_us: int = 100
    # numDevices for the MC object = 1 (this Prefill) + consumer TP size.
    # 0 = derive from the consumer's advertised tp_size at registration.
    nvls_num_devices: int = 0
    # Broadcast Decode TP0's topk_indices to TP1..TP(K-1) so all K ranks build
    # bitwise-identical FetchRequests instead of diverging on 1-ULP top-k ties.
    nvls_sync_topk: bool = True
    # Use custom NVLink P2P broadcast kernel (~2-3 us) instead of NCCL (~11 us).
    nvls_p2p_topk: bool = True
    # Skip redundant paged_mqa_logits + topk on Decode TP1..TP(K-1) since TP0's
    # topk_indices overwrites theirs via broadcast (also tightens gather skew).
    nvls_skip_slave_indexer: bool = True
    # Leader-only NVLS publish: all K Decode TP ranks compute local DPM/map
    # from the broadcast topk_indices, but only TP0 publishes FetchRequest to
    # Prefill; Prefill skips gather+cmp and broadcasts KV + completion_seq to
    # all K ranks immediately.
    nvls_leader_only: bool = False
    # Zero-wave-quantization GPU-resident Hot-Page Writeback for NVLS:
    # shares the same 4 P-side CTAs via preemptible micro-windows and anchors
    # 4-way sharded D_c->P_c push+promote strictly inside [wait_completion_L].
    nvls_hot_wb: bool = False
    # Override CTA count for ukv_hot_swap_and_push_wb_kernel (0 = auto 4..16).
    nvls_hot_wb_ctas: int = 0
    # Decode TP Batch-Split Indexer: partition decode requests across TP ranks
    # for paged_mqa_logits + topk, then symmetrically AllGather topk_indices
    # (via NVLS multimem.st P2P kernel when available, else NCCL fallback).
    indexer_batch_split: bool = False
    # Minimum decode batch_size (requests) required to activate Batch-Split.
    # Keeps bs=1 on the original unsharded path with zero synchronization cost.
    indexer_batch_split_min_reqs: int = 2
    # Optional snake-order reordering by seq_len to balance variable-length
    # decode requests across TP shards.
    indexer_snake_order: bool = False
    # Attention-Only Batch-Split MLA (WS-1A): partition decode tokens across
    # TP ranks via 1-hop SM90 P2P All-to-All around FlashMLA_Sparse so each
    # rank attends T/W tokens over W*H_local heads with zero KV redundancy.
    mla_batch_split: bool = False
    mla_batch_split_min_tokens: int = 10
    mla_batch_split_group_size: int = 0
    mla_batch_split_p2p: bool = True
    mla_batch_split_num_ctas: int = 32
    mla_batch_split_pdl: bool = False

    @property
    def archive_transport_enabled(self) -> bool:
        """Whether the decode-to-producer archive channel must run."""
        return self.archive_enabled or self.apc_restore

    def __post_init__(self) -> None:
        if self.page_placement not in _PAGE_PLACEMENTS:
            raise ValueError(
                "page_placement must be scheduler or worker, got "
                f"{self.page_placement!r}."
            )
        if self.resident_page_ratio != -1 and not (
            0.0 < self.resident_page_ratio <= 1.0
        ):
            raise ValueError(
                "resident_page_ratio must be in (0, 1], or -1 for the legacy "
                "fixed page budget, got "
                f"{self.resident_page_ratio}."
            )
        if self.staging_max_bytes is not None and self.staging_max_bytes <= 0:
            raise ValueError(
                f"staging_max_bytes must be positive, got {self.staging_max_bytes}."
            )
        if self.staging_partitions <= 0:
            raise ValueError(
                f"staging_partitions must be positive, got {self.staging_partitions}."
            )
        if self.staging_units < 0:
            raise ValueError(
                f"staging_units must be non-negative, got {self.staging_units}."
            )
        if self.retained_page_budget < 0:
            raise ValueError(
                "retained_page_budget must be non-negative, got "
                f"{self.retained_page_budget}."
            )
        if self.retained_ttl_events < 0:
            raise ValueError(
                "retained_ttl_events must be non-negative, got "
                f"{self.retained_ttl_events}."
            )
        if self.replacement_scratch_pages < 0:
            raise ValueError(
                "replacement_scratch_pages must be non-negative, got "
                f"{self.replacement_scratch_pages}."
            )
        if self.page_placement == "worker" and (
            self.retained_page_budget != 0 or self.retained_ttl_events != 0
        ):
            raise ValueError(
                "worker page placement is incompatible with retained-page "
                "budget or TTL; set both to 0."
            )
        if self.replacement_enabled and self.replacement_scratch_pages <= 0:
            raise ValueError(
                "replacement_scratch_pages must be positive when "
                "replacement_enabled is true."
            )
        if self.producer_apc and not self.enabled:
            raise ValueError("UNIFIED_KV_PRODUCER_APC requires UNIFIED_KV=1.")
        capacity = self.swapped_ring_capacity
        if not 0 < capacity <= 1 << 31 or capacity & (capacity - 1):
            raise ValueError(
                "UNIFIED_KV_SWAPPED_RING_CAPACITY must be a power of two in "
                f"[1, 2^31], got {capacity}."
            )
        if not (0.0 <= self.prefix_cache_ratio <= 1.0):
            raise ValueError(
                "UNIFIED_KV_PREFIX_CACHE_RATIO must be in [0, 1], got "
                f"{self.prefix_cache_ratio}."
            )
        if self.prefix_cache_ratio > 0 and not self.producer_apc:
            raise ValueError(
                "UNIFIED_KV_PREFIX_CACHE_RATIO requires UNIFIED_KV_PRODUCER_APC=1."
            )
        if self.archive_enabled and not self.enabled:
            raise ValueError("UNIFIED_KV_ARCHIVE_ENABLED requires UNIFIED_KV=1.")
        if self.producer_c4a_permute and not self.enabled:
            raise ValueError("UNIFIED_KV_PRODUCER_C4A_PERMUTE requires UNIFIED_KV=1.")
        if self.c4a_permute_keys not in _C4A_PERMUTE_KEYS_MODES:
            raise ValueError(
                "UNIFIED_KV_C4A_PERMUTE_KEYS must be swap, evict or auto, got "
                f"{self.c4a_permute_keys!r}."
            )
        if not math.isfinite(self.archive_timeout_s) or self.archive_timeout_s <= 0:
            raise ValueError(
                "UNIFIED_KV_ARCHIVE_TIMEOUT_S must be finite and positive, got "
                f"{self.archive_timeout_s}."
            )
        if self.archive_max_inflight <= 0 or self.archive_max_blocks <= 0:
            raise ValueError("Archive in-flight and block budgets must be positive.")
        self._validate_eviction_policy()
        self._validate_token_buffer()
        if self.apc_restore and not (self.enabled and self.conserve_pool):
            raise ValueError(
                "UNIFIED_KV_APC_RESTORE requires UNIFIED_KV=1 and pool conservation."
            )
        if self.apc_restore_max_inflight <= 0:
            raise ValueError("UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT must be positive.")
        if self.store_export and not self.apc_restore:
            raise ValueError("UNIFIED_KV_STORE_EXPORT requires UNIFIED_KV_APC_RESTORE.")
        if self.store_export_tail_segments < -1:
            raise ValueError(
                "UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS must be >= -1, got "
                f"{self.store_export_tail_segments}."
            )
        if self.store_export_at_handoff and self.role == "producer":
            # Inert on a consumer, which may share the producer's environment.
            missing = [
                name
                for name, enabled in (
                    ("UNIFIED_KV_STORE_EXPORT", self.store_export),
                    ("UNIFIED_KV_PRODUCER_APC", self.producer_apc),
                    ("UNIFIED_KV_CONSERVE_POOL", self.conserve_pool),
                    ("UNIFIED_KV_PEER_FETCH", self.peer_fetch_enabled),
                )
                if not enabled
            ]
            if missing:
                raise ValueError(
                    "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF requires " + ", ".join(missing)
                )
        if self.store_checkpoint_step_write and self.role == "producer":
            # Inert on a consumer, which may share the producer's environment.
            missing = [
                name
                for name, enabled in (
                    ("UNIFIED_KV_STORE_EXPORT", self.store_export),
                    ("UNIFIED_KV_PRODUCER_APC", self.producer_apc),
                    ("UNIFIED_KV_CONSERVE_POOL", self.conserve_pool),
                    ("UNIFIED_KV_PEER_FETCH", self.peer_fetch_enabled),
                )
                if not enabled
            ]
            if missing:
                raise ValueError(
                    "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE requires "
                    + ", ".join(missing)
                )
        if not (
            math.isfinite(self.store_export_gate_expect_timeout_s)
            and 0 < self.store_export_gate_expect_timeout_s < 300
        ):
            raise ValueError(
                "UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S must be in (0, 300) "
                "(the consumer's owner-binding deadline), got "
                f"{self.store_export_gate_expect_timeout_s}."
            )
        if self.store_generated not in _STORE_GENERATED:
            raise ValueError(
                "UNIFIED_KV_STORE_GENERATED must be auto, 0 or 1, got "
                f"{self.store_generated!r}."
            )
        if self.early_peer_fetch_install not in _EARLY_PEER_FETCH_INSTALLS:
            raise ValueError(
                "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL must be 0, shadow or 1, got "
                f"{self.early_peer_fetch_install!r}."
            )
        if not self.post_dispatch <= POST_DISPATCH_ITEMS:
            raise ValueError(
                "UNIFIED_KV_POST_DISPATCH items must be among "
                f"{', '.join(sorted(POST_DISPATCH_ITEMS))}, got "
                f"{', '.join(sorted(self.post_dispatch - POST_DISPATCH_ITEMS))}."
            )
        if (
            not math.isfinite(self.apc_restore_timeout_s)
            or self.apc_restore_timeout_s <= 0
        ):
            raise ValueError(
                "UNIFIED_KV_APC_RESTORE_TIMEOUT_S must be finite and positive, got "
                f"{self.apc_restore_timeout_s}."
            )
        self._validate_staging_addressing()
        if self.producer_apc and self.role != "producer":
            # Not an error: the producer scheduler legitimately builds a
            # consumer-view copy via replace(role="consumer") when deriving
            # handoff policies, and on a real consumer the flag is inert —
            # the eviction ring is only allocated by the producer host and
            # the drain is gated on role=="producer". Warn only.
            logger.warning(
                "UNIFIED_KV_PRODUCER_APC is set on a non-producer role "
                "(%s); it has no effect there.",
                self.role,
            )
        if self.conserve_pool:
            if not self.enabled:
                raise ValueError("pool conservation requires UNIFIED_KV=1")
            if self.role not in ("producer", "consumer"):
                raise ValueError(
                    "pool conservation requires an explicit producer or consumer role"
                )
            if not self.peer_fetch_enabled:
                raise ValueError("pool conservation requires UNIFIED_KV_PEER_FETCH=1")
            if self.role == "consumer" and self.page_placement != "worker":
                raise ValueError("pool conservation requires worker page placement")
            if self.role == "consumer" and not self.worker_placement_fast_path:
                raise ValueError(
                    "pool conservation requires the worker placement fast path: "
                    "without it the remap path has no writeback transport and "
                    "ownership would silently diverge"
                )
        if self.nvls_multicast:
            if not self.peer_fetch_enabled:
                raise ValueError(
                    "UNIFIED_KV_NVLS_MULTICAST requires UNIFIED_KV_PEER_FETCH=1"
                )
            if not 1 <= self.nvls_persistent_ctas <= 32:
                raise ValueError(
                    "UNIFIED_KV_NVLS_CTAS must be in [1, 32], got "
                    f"{self.nvls_persistent_ctas}."
                )
        if self.nvls_hot_wb_ctas < 0 or self.nvls_hot_wb_ctas > 16:
            raise ValueError(
                "UNIFIED_KV_NVLS_HOT_WB_CTAS must be in [0, 16], got "
                f"{self.nvls_hot_wb_ctas}."
            )
        for name in (
            "row_metadata_max_bytes",
            "writeback_descriptor_slots",
            "writeback_scratch_pages",
            "writeback_entries_per_desc",
            "warm_release_timeout_ms",
            "writeback_drain_timeout_ms",
            "staging_max_decode_rows",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.conserve_pool and (
            self.writeback_descriptor_slots == 0
            or self.writeback_scratch_pages == 0
            or self.writeback_entries_per_desc == 0
            or self.writeback_entries_per_desc > self.writeback_scratch_pages
        ):
            raise ValueError(
                "conservation writeback capacity must satisfy positive descriptor "
                "and scratch capacities, with entries_per_desc <= scratch_pages"
            )
        if self.csa_storage_page_size not in _CSA_STORAGE_PAGE_SIZES:
            raise ValueError(
                "csa_storage_page_size must be one of 16, 32, 64, got "
                f"{self.csa_storage_page_size}."
            )
        if not self.enabled and self.csa_storage_page_size != 64:
            raise ValueError(
                "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE requires UNIFIED_KV=1 "
                "when set to 16 or 32."
            )
        if self.enabled and self.csa_storage_page_size != 64:
            # The 16/32 storage page is validated on NVIDIA CUDA only
            # (docs/design/deepseek-v4-csa-page16-kernel-audit.md). Fail
            # closed at startup on out-of-scope platforms instead of
            # silently running kernels with an untested page geometry.
            from vllm.platforms import current_platform

            if current_platform.is_rocm() or current_platform.is_xpu():
                raise ValueError(
                    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE != 64 is only "
                    "supported on NVIDIA CUDA in this version; ROCm and XPU "
                    "kernels have not been validated for CSA storage pages "
                    "16/32."
                )

    def _validate_eviction_policy(self) -> None:
        if self.eviction_policy not in _EVICTION_POLICIES:
            raise ValueError(
                f"eviction_policy must be lru or hot, got {self.eviction_policy!r}."
            )
        if self.hot_threshold_mode not in _HOT_THRESHOLD_MODES:
            raise ValueError(
                "hot_threshold_mode must be none, relative or absolute, got "
                f"{self.hot_threshold_mode!r}."
            )
        if not (math.isfinite(self.hot_decay) and 0.0 < self.hot_decay < 1.0):
            raise ValueError(
                f"UNIFIED_KV_HOT_DECAY must be in (0, 1), got {self.hot_decay}."
            )
        if self.hot_max_swaps < 0:
            raise ValueError(
                f"UNIFIED_KV_HOT_MAX_SWAPS must be non-negative, got "
                f"{self.hot_max_swaps}."
            )
        if not math.isfinite(self.hot_threshold):
            raise ValueError(
                f"UNIFIED_KV_HOT_THRESHOLD must be finite, got {self.hot_threshold}."
            )
        if self.hot_threshold_mode == "relative" and self.hot_threshold < 1.0:
            raise ValueError(
                "UNIFIED_KV_HOT_THRESHOLD must be >= 1 in relative mode, got "
                f"{self.hot_threshold}."
            )
        if self.hot_threshold_mode == "absolute" and self.hot_threshold <= 0.0:
            raise ValueError(
                "UNIFIED_KV_HOT_THRESHOLD must be positive in absolute mode, got "
                f"{self.hot_threshold}."
            )
        if self.eviction_policy != "hot":
            return
        if not self.enabled:
            raise ValueError("UNIFIED_KV_EVICTION_POLICY=hot requires UNIFIED_KV=1.")
        if self.role == "consumer" and self.page_placement != "worker":
            raise ValueError(
                "UNIFIED_KV_EVICTION_POLICY=hot requires worker page placement."
            )

    def _validate_token_buffer(self) -> None:
        if self.token_buffer_slots < 0:
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_SLOTS must be non-negative, got "
                f"{self.token_buffer_slots}."
            )
        if self.token_buffer_policy not in _TOKEN_BUFFER_POLICIES:
            raise ValueError(
                "token_buffer_policy must be lru or lrfu, got "
                f"{self.token_buffer_policy!r}."
            )
        if not (
            math.isfinite(self.token_buffer_decay)
            and 0.0 < self.token_buffer_decay < 1.0
        ):
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_DECAY must be in (0, 1), got "
                f"{self.token_buffer_decay}."
            )
        if self.token_buffer_min_batch < 0:
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH must be non-negative, got "
                f"{self.token_buffer_min_batch}."
            )
        if self.token_buffer_fill not in _TOKEN_BUFFER_FILLS:
            raise ValueError(
                "token_buffer_fill must be auto, inline, stream or merged, got "
                f"{self.token_buffer_fill!r}."
            )
        if self.token_buffer_slots == 0 or self.role != "consumer":
            return
        if self.token_buffer_slots > _TOKEN_BUFFER_MAX_SLOTS:
            raise ValueError(
                f"UNIFIED_KV_TOKEN_BUFFER_SLOTS must be <= {_TOKEN_BUFFER_MAX_SLOTS}, "
                f"got {self.token_buffer_slots}."
            )
        if not self.uses_partial_warm_policy:
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_SLOTS requires UNIFIED_KV=1 with a "
                "partial warm policy."
            )
        if self.page_placement != "worker" or not self.peer_fetch_enabled:
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_SLOTS requires worker page placement "
                "and UNIFIED_KV_PEER_FETCH=1."
            )
        if not self.c4a_bundle_layout:
            # One block id list must address the buffer in every CSA layer.
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_SLOTS requires UNIFIED_KV_C4A_BUNDLE_LAYOUT=1."
            )
        # Whether each partial layer owns its group and stores this page is
        # checked on the final KV cache groups (check_token_buffer_groups).
        if self.token_buffer_slots % self.csa_storage_page_size != 0:
            raise ValueError(
                "UNIFIED_KV_TOKEN_BUFFER_SLOTS must be a multiple of "
                f"UNIFIED_KV_CSA_STORAGE_PAGE_SIZE, got {self.token_buffer_slots} "
                f"with page size {self.csa_storage_page_size}."
            )

    def _validate_staging_addressing(self) -> None:
        if self.staging_addressing not in _STAGING_ADDRESSINGS:
            raise ValueError(
                "staging_addressing must be auto, page or token, got "
                f"{self.staging_addressing!r}."
            )
        if self.staging_addressing != "token" or self.role == "producer":
            return
        missing = self.token_staging_missing(self.eviction_policy)
        if missing:
            raise ValueError(
                "UNIFIED_KV_STAGING_ADDRESSING=token requires " + ", ".join(missing)
            )

    def token_staging_missing(self, eviction_policy: str) -> list[str]:
        """The token-staging prerequisites this config lacks under a policy."""
        # The token-addressed arena only holds K whole pages per request,
        # which only the hot planner bounds, and only the native writeback
        # planner admits from staging by whole-page ordinal.
        requirements = (
            (self.enabled, "UNIFIED_KV=1"),
            (self.peer_fetch_enabled, "UNIFIED_KV_PEER_FETCH=1"),
            (self.peer_fetch_copy_mode == 9, "UNIFIED_KV_PEER_FETCH_COPY_MODE=9"),
            (
                eviction_policy == "hot" and self.hot_max_swaps > 0,
                "UNIFIED_KV_EVICTION_POLICY=hot with UNIFIED_KV_HOT_MAX_SWAPS > 0",
            ),
            (
                self.conserve_pool and self.page_placement == "worker",
                "UNIFIED_KV_CONSERVE_POOL=1 with worker page placement",
            ),
        )
        return [name for met, name in requirements if not met]

    @property
    def token_staging(self) -> bool:
        """Whether this consumer's fetches stage token-addressed."""
        return self.staging_addressing == "token" and self.role != "producer"

    @property
    def token_buffer_enabled(self) -> bool:
        """Whether this consumer keeps a token-granular miss buffer."""
        return (
            self.token_buffer_slots > 0
            and self.role == "consumer"
            and self.split_attention_enabled
        )

    @property
    def token_buffer_blocks_per_request(self) -> int:
        """Bundle blocks one request holds for its token buffer."""
        if not self.token_buffer_enabled:
            return 0
        return self.token_buffer_slots // self.csa_storage_page_size

    def worker_lru_kwargs(self) -> dict[str, object]:
        """Return the replacement-policy arguments for ``make_worker_kv_lru``."""
        return {
            "eviction_policy": self.eviction_policy,
            "hot_decay": self.hot_decay,
            "hot_max_swaps": self.hot_max_swaps,
            "hot_threshold_mode": self.hot_threshold_mode,
            "hot_threshold": self.hot_threshold,
            "hot_evict_selected": self.hot_evict_selected,
            **({"token_staging": True} if self.token_staging else {}),
        }

    @property
    def csa_main_block_size(self) -> int:
        """Return C4A original-token slots for the configured storage page."""
        return self.csa_storage_page_size * 4

    def csa_main_block_size_for(self, default_block_size: int) -> int:
        """Return the C4A main block size after applying the storage page.

        The configured storage page only takes effect for DeepSeek V4 C4A main
        KV when Unified KV is enabled and a non-default page is set; every
        other caller-visible layout keeps ``default_block_size``.
        """
        if self.enabled and self.csa_storage_page_size != 64:
            return self.csa_main_block_size
        return default_block_size

    @property
    def uses_partial_warm_policy(self) -> bool:
        return self.enabled and self.warm_policy != "all"

    @property
    def worker_page_placement(self) -> bool:
        """Whether the worker owns page replacement decisions."""
        return self.enabled and self.page_placement == "worker"

    def resident_pages(self, logical_pages: int) -> int:
        """Return the initial resident-page count for one request/layer.

        A ratio in (0, 1] makes the count proportional to the logical page
        count and ignores ``warm_page_budget``; ``-1`` keeps the legacy fixed
        budget (capped by ``warm_page_budget`` when it is positive).
        """
        logical_pages = max(0, int(logical_pages))
        if logical_pages == 0:
            return 0
        if self.warm_policy == "all":
            return logical_pages
        ratio_budget = proportional_page_budget(
            logical_pages,
            None if self.resident_page_ratio == -1 else self.resident_page_ratio,
        )
        if ratio_budget is not None:
            return ratio_budget
        if self.warm_page_budget > 0:
            return min(logical_pages, self.warm_page_budget)
        return logical_pages

    @property
    def split_attention_enabled(self) -> bool:
        """Whether decode runs local/remote passes plus an LSE merge.

        Split attention exists only to serve pages that are not resident, so it
        would add a second kernel launch per layer for no benefit when every
        page is local. It therefore follows the partial warm policy on the
        consumer. A producer never fetches remote pages and has no staging
        provider, so it must keep the ordinary single-pass attention path.
        """
        return self.uses_partial_warm_policy and self.role != "producer"

    @property
    def peer_fetch_available(self) -> bool:
        """Whether the GPU-driven miss-page fetch may be attempted.

        The fast path writes staging slots at positions the compact request
        itself defines, so it presupposes the worker owning page placement; and
        it only has anything to fetch when residency is partial. Both are
        preconditions rather than preferences, so an enabled flag alone is not
        enough.
        """
        return (
            self.peer_fetch_enabled
            and self.split_attention_enabled
            and self.worker_page_placement
        )

    @property
    def requires_piecewise_cudagraph(self) -> bool:
        """Whether Unified KV needs host execution between CUDA graph pieces.

        Partial-residency decode performs host-side staging, transfer
        completion, and admission work inside the DeepSeek V4 attention
        boundary. Those operations cannot be replayed from a full CUDA graph,
        so the surrounding model must use piecewise/breakable capture — unless
        ``full_cudagraph_decode`` keeps them behind the unconditional eager
        break at ``forward_mqa``, which makes the rest of the decode forward
        capturable as a full graph again.
        """
        return self.split_attention_enabled and not self.full_cudagraph_decode

    def remote_topk_width(self, index_topk: int) -> int:
        """Return the fixed padded top-k width for the remote pass.

        ``FlashMLASchedMeta`` asserts ``extra_topk`` equals the last dimension
        of ``extra_indices_in_kvcache`` on every call against the same plan,
        but the per-event miss count varies. The remote pass therefore always
        presents this width and expresses the real count through
        ``extra_topk_length``. The width is the worst case: a top-k over
        ``index_topk`` compressed tokens can select at most ``index_topk``
        distinct pages.
        """
        if index_topk <= 0:
            raise ValueError(f"index_topk must be positive, got {index_topk}.")
        return index_topk

    def remote_blocks_require_guard(
        self,
        *,
        backend_supports_remote_blocks: bool = False,
    ) -> bool:
        return (
            self.uses_partial_warm_policy
            and not self.dry_run
            and not self.allow_remote_blocks
            and not backend_supports_remote_blocks
        )

    def validate_runtime_safety(
        self,
        *,
        backend_supports_remote_blocks: bool = False,
    ) -> None:
        """Reject unsafe partial policies before remote sentinels reach kernels."""
        if self.remote_blocks_require_guard(
            backend_supports_remote_blocks=backend_supports_remote_blocks
        ):
            raise RuntimeError(
                "Unified KV partial warm policies require dry-run mode, an "
                "explicit remote-block allowance, or a backend that supports "
                "remote blocks. Set UNIFIED_KV_DRY_RUN=1 for metadata-only "
                "validation."
            )

    def validate_conservation_runtime(
        self,
        *,
        producer_tp_size: int | None = None,
        consumer_tp_size: int | None = None,
        producer_prefix_caching: bool | None = None,
        peer_fetch_ready: bool | None = None,
    ) -> None:
        """Validate deployment facts that are unavailable during env parsing.

        Args:
            producer_tp_size: Producer tensor-parallel size.
            consumer_tp_size: Consumer tensor-parallel size.
            producer_prefix_caching: Whether producer prefix caching is on.
            peer_fetch_ready: Whether the owning peer-fetch host is READY.

        Raises:
            RuntimeError: If a conservation precondition is not satisfied.
        """
        if not self.conserve_pool:
            return
        if (
            producer_tp_size is not None
            and consumer_tp_size is not None
            and producer_tp_size != consumer_tp_size
            and producer_tp_size != 1
        ):
            raise RuntimeError(
                "Unified KV pool conservation requires equal producer and "
                "consumer tensor-parallel sizes (or DP producer with TP=1)."
            )
        if producer_prefix_caching and not self.producer_apc:
            # With the explicit opt-in, conservation coexists with producer
            # prefix caching: the writeback-evict hook retires hashes on
            # swapped producer blocks and the terminal path drains pending
            # writebacks before freeing (see staging_provider / scheduler).
            # Without it, a cached entry can point at bytes a consumer
            # writeback silently replaced, so keep failing closed.
            raise RuntimeError(
                "Unified KV pool conservation does not support producer prefix "
                "caching without UNIFIED_KV_PRODUCER_APC=1."
            )
        if peer_fetch_ready is False:
            raise RuntimeError(
                "Unified KV pool ownership release requires a READY peer-fetch host."
            )


def get_unified_kv_config(
    env: Mapping[str, str] | None = None,
) -> UnifiedKVConfig:
    """Return the Unified KV configuration.

    The process environment is static after startup, so the no-argument form
    (the production path) is parsed once and cached; it shows up on the
    decode hot path and re-parsing ``os.environ`` costs ~80us per call.
    Callers passing an explicit ``env`` mapping (tests) always get a fresh
    parse. Tests that mutate ``os.environ`` must call
    :func:`reset_unified_kv_config_cache` first.
    """
    if env is not None:
        return _parse_unified_kv_config(env)
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        _CACHED_CONFIG = _parse_unified_kv_config(os.environ)
    return _CACHED_CONFIG


_CACHED_CONFIG: UnifiedKVConfig | None = None


def split_window_groups_for_universal_block(config: UnifiedKVConfig) -> bool:
    """Return whether bounded-window groups are split to narrow the block.

    Role-independent on purpose: the P/D handoff carries one block-id list per
    KV cache group, so producer and consumer must agree on the group
    structure. Only the *byte layout* differs by role (see
    ``use_packed_region_split``); the grouping must not.
    """
    return config.enabled and config.c4a_bundle_layout


def balance_window_groups_across_pp(config: UnifiedKVConfig) -> bool:
    """Return whether the window-group split follows the pipeline stages.

    Role-independent for the same reason as
    :func:`split_window_groups_for_universal_block`.
    """
    return (
        split_window_groups_for_universal_block(config)
        and config.pp_balanced_window_groups
    )


def use_packed_region_split(config: UnifiedKVConfig) -> bool:
    """Return whether the CSA slots get their own overlapping block region.

    Splitting the slot map narrows the universal block to the widest region
    instead of the sum of every slot, and the block width is what decides how
    many blocks the pool holds.

    Both P and D use the full split by default. Unified handoff explicitly
    selects only the live suffix of bounded-window groups, matching the
    ordinary NIXL clipping path.
    """
    return (
        config.enabled
        and config.c4a_bundle_layout
        and (
            config.role == "consumer"
            or (config.role == "producer" and config.producer_region_split)
        )
    )


def use_c4a_bundle_allocator(config: UnifiedKVConfig) -> bool:
    """Return whether the partial CSA layers draw from one shared id space.

    The bundle allocator is what makes an overlapping CSA region safe: two
    independent free lists over the same bytes would hand the same address out
    twice. It must therefore be on wherever :func:`use_packed_region_split`
    is -- the coordinator fails closed otherwise -- but it may be on alone,
    which swaps the allocator and leaves the block width untouched. That
    combination is the other half of the bisect.
    """
    return (
        config.enabled
        and config.c4a_bundle_layout
        and (
            config.role == "consumer"
            or (config.role == "producer" and config.producer_bundle_alloc)
        )
    )


def producer_c4a_permutation_disabled_reason(config: UnifiedKVConfig) -> str | None:
    """Return why the producer C4A permutation is off, or None when it is on."""
    if not config.producer_c4a_permute:
        return "UNIFIED_KV_PRODUCER_C4A_PERMUTE=0"
    if not config.enabled:
        return "UNIFIED_KV=0"
    if config.role != "producer":
        return f"role={config.role}"
    if not config.conserve_pool:
        return "UNIFIED_KV_CONSERVE_POOL=0"
    if not use_c4a_bundle_allocator(config):
        return "C4A bundle allocator is off"
    return None


def early_peer_fetch_install_mode(config: UnifiedKVConfig) -> str:
    """Return the effective UNIFIED_KV_EARLY_PEER_FETCH_INSTALL mode.

    Only a producer installs peer-fetch rows. A C4A permutation moves pages
    after the final prefill chunk; the workers regroup the rows with them.
    """
    mode = config.early_peer_fetch_install
    if mode == "0" or config.role != "producer" or not config.peer_fetch_enabled:
        return "0"
    logger.info_once("Unified KV early peer-fetch install: mode=%s.", mode)
    return mode


def late_recv_poll_enabled(config: UnifiedKVConfig) -> bool:
    """Whether UNIFIED_KV_LATE_RECV_POLL is in effect (producer only)."""
    return config.late_recv_poll and config.role == "producer"


def drain_before_schedule_enabled(config: UnifiedKVConfig) -> bool:
    """Whether UNIFIED_KV_DRAIN_BEFORE_SCHEDULE is in effect (producer only)."""
    return config.drain_before_schedule and config.role == "producer"


def fit_chunks_to_kv_enabled(config: UnifiedKVConfig) -> bool:
    """Whether UNIFIED_KV_FIT_CHUNKS_TO_KV is in effect (producer only)."""
    return config.fit_chunks_to_kv and config.role == "producer"


PREEMPTED_STOP_REASON = "ukv_preempted"


def preempt_resubmit_enabled(config: UnifiedKVConfig) -> bool:
    """Whether UNIFIED_KV_PREEMPT_RESUBMIT is in effect (consumer only)."""
    return config.preempt_resubmit and config.role == "consumer"


def post_dispatch_items(config: UnifiedKVConfig) -> frozenset[str]:
    """UNIFIED_KV_POST_DISPATCH items in effect (producer only)."""
    if config.role != "producer" or not config.post_dispatch:
        return frozenset()
    logger.info_once(
        "Unified KV post-dispatch work: %s.", ",".join(sorted(config.post_dispatch))
    )
    return config.post_dispatch


def load_lookahead_steps(config: UnifiedKVConfig) -> int:
    """UNIFIED_KV_LOAD_LOOKAHEAD_STEPS in effect: 0 off, producer only."""
    return config.load_lookahead_steps if config.role == "producer" else 0


def use_producer_c4a_permutation(config: UnifiedKVConfig) -> bool:
    """Return whether producer C4A pages are regrouped before publication.

    The regrouping only pays off when the initial warm release really returns
    memory (conservation) and when one physical block serves every C4A layer
    (the bundle allocator); everywhere else it is a no-op that must stay off.
    """
    return producer_c4a_permutation_disabled_reason(config) is None


def use_producer_prefill_window_recycling(config: UnifiedKVConfig) -> bool:
    """Return whether bounded-window blocks need producer-local recycling.

    Chunked prefill evaluates many query positions in one forward, so their
    visible windows overlap across the chunk. With overlapping packed regions,
    blocks that leave the scheduler's current window must not return to the
    cross-region pool while that producer request can still reuse them.

    Decode is deliberately excluded: each decode step evaluates only the
    current query position, so blocks outside its one live window can return
    through the normal global-pool path.

    Producer APC takes precedence and disables recycling: recycled blocks
    bypass the free queue while potentially carrying prefix-cache hashes, and
    the global-pool free path (the pre-recycling producer behavior, validated
    by every benchmark before 8442ff5f5) preserves the native APC lifecycle —
    freed blocks keep their hash and become LRU eviction candidates.
    """
    if config.producer_apc:
        return False
    if os.environ.get("UNIFIED_KV_PRODUCER_WINDOW_RECYCLING") == "0":
        # Diagnostic kill-switch: producer-local recycling is the suspect in
        # the 067c2703 EOS-position logit shift (2026-09-08).
        return False
    return config.role == "producer" and use_packed_region_split(config)


def default_prefix_cache_retention_interval(
    config: UnifiedKVConfig, scheduler_block_size: int
) -> int | None:
    """Window-tail retention when VLLM_PREFIX_CACHE_RETENTION_INTERVAL is unset.

    A tail every ``STORE_EXPORT_TAIL_INTERVAL`` tokens lets a prompt that shares
    only a prefix with an earlier one (the same document, a different
    question) hit at most that many tokens short of the shared length.

    Returns:
        For a store-exporting producer with ``store_export_sparse_tails``,
        ``STORE_EXPORT_TAIL_INTERVAL``, or ``0`` (replay boundaries only) if it
        is not a multiple of ``scheduler_block_size``; else ``None`` (dense).
    """
    if not (
        config.producer_apc and config.store_export and config.store_export_sparse_tails
    ):
        return None
    if STORE_EXPORT_TAIL_INTERVAL % scheduler_block_size:
        return 0
    return STORE_EXPORT_TAIL_INTERVAL


def reset_unified_kv_config_cache() -> None:
    """Drop the cached production config (test isolation only)."""
    global _CACHED_CONFIG
    _CACHED_CONFIG = None


_MPS_CLIENT_VARS = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY")


def drop_consumer_mps_environment(
    environ: dict[str, str] | None = None,
) -> bool:
    """Keep a consumer's workers out of MPS.

    A CUDA process joins MPS when it initializes with the control daemon's
    pipe directory in its environment. Only the producer's copy-engine child
    needs that; a consumer inheriting the variables from a shared launch
    environment would run its own kernels as an MPS client. Call in the
    process that spawns the workers, before they start.

    Returns:
        Whether any MPS variable was removed.
    """
    environ = os.environ if environ is None else environ
    config = (
        get_unified_kv_config()
        if environ is os.environ
        else get_unified_kv_config(environ)
    )
    if not (config.enabled and config.role == "consumer") or config.consumer_mps:
        return False
    dropped = [name for name in _MPS_CLIENT_VARS if environ.pop(name, None)]
    if dropped:
        logger.info(
            "Unified KV consumer: workers start outside MPS (unset %s)", dropped
        )
    return bool(dropped)


def override_unified_kv_config(**changes: Any) -> UnifiedKVConfig:
    """Replace fields of this process's cached production config.

    For settings resolved after startup from facts the environment does not
    carry (staging addressing from the KV cache specs); every later
    :func:`get_unified_kv_config` call returns the result. The replacement is
    validated like a parsed config.
    """
    global _CACHED_CONFIG
    _CACHED_CONFIG = replace(get_unified_kv_config(), **changes)
    return _CACHED_CONFIG


def _parse_unified_kv_config(
    env: Mapping[str, str],
) -> UnifiedKVConfig:
    """Parse Unified KV configuration from an environment mapping."""
    enabled = _parse_bool(env, "UNIFIED_KV", default=False)
    role = _parse_role(env)
    conserve_pool = _parse_bool(env, "UNIFIED_KV_CONSERVE_POOL", default=True)
    producer_apc = _parse_bool(env, "UNIFIED_KV_PRODUCER_APC", default=False)
    peer_fetch_enabled = _parse_bool(env, "UNIFIED_KV_PEER_FETCH", default=False)
    store_export = _parse_bool(env, "UNIFIED_KV_STORE_EXPORT", default=False)
    apc_restore = _parse_optional_bool(env, "UNIFIED_KV_APC_RESTORE")
    if apc_restore is None:
        # A conserving consumer restores only toward producers that serve
        # restores, which a conserving producer does whenever its prefix
        # cache is on: without restore that cache keeps ~one page per prompt.
        apc_restore = (
            enabled
            and conserve_pool
            and (role == "consumer" or (role == "producer" and producer_apc))
        )
    store_checkpoint_step_write = _parse_optional_bool(
        env, "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE"
    )
    if store_checkpoint_step_write is None:
        # A tail no connector takes is released in the step that pinned it,
        # so a producer without a store connector only pays the pin.
        store_checkpoint_step_write = (
            role == "producer"
            and store_export
            and producer_apc
            and conserve_pool
            and peer_fetch_enabled
        )
    producer_c4a_permute = _parse_bool(
        env, "UNIFIED_KV_PRODUCER_C4A_PERMUTE", default=False
    )
    store_export_at_handoff = _parse_optional_bool(
        env, "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF"
    )
    if store_export_at_handoff is None:
        # With the prompt in the store from its handoff, the consumer skips
        # restores that add nothing to it; under pool conservation those only
        # re-home pages the producer's small prefix cache soon evicts.
        store_export_at_handoff = (
            role == "producer"
            and store_export
            and producer_apc
            and conserve_pool
            and peer_fetch_enabled
            and not producer_c4a_permute
        )
    async_table_commit = _parse_optional_bool(env, "UNIFIED_KV_ASYNC_TABLE_COMMIT")
    if async_table_commit is None:
        async_table_commit = enabled and role == "consumer"
    return UnifiedKVConfig(
        enabled=enabled,
        role=role,
        page_placement=_parse_page_placement(env),
        resident_page_ratio=_parse_ratio(env),
        warm_policy=_parse_policy(env),
        warm_page_budget=_parse_nonnegative_int(env, "UNIFIED_KV_WARM_PAGE_BUDGET", 0),
        stride=_parse_positive_int(env, "UNIFIED_KV_STRIDE", 1),
        dry_run=_parse_bool(env, "UNIFIED_KV_DRY_RUN", default=False),
        allow_remote_blocks=_parse_bool(
            env, "UNIFIED_KV_ALLOW_REMOTE_BLOCKS", default=False
        ),
        require_handoff=_parse_bool(env, "UNIFIED_KV_REQUIRE_HANDOFF", default=False),
        csa_storage_page_size=_parse_csa_storage_page_size(env),
        staging_max_bytes=(
            _parse_positive_int(env, "UNIFIED_KV_STAGING_MAX_BYTES", 1)
            if _get(env, "UNIFIED_KV_STAGING_MAX_BYTES", "")
            else None
        ),
        staging_partitions=_parse_positive_int(
            env, "UNIFIED_KV_STAGING_PARTITIONS", _DEFAULT_STAGING_PARTITIONS
        ),
        staging_units=_parse_nonnegative_int(
            env, "UNIFIED_KV_STAGING_UNITS", _DEFAULT_STAGING_UNITS
        ),
        retained_page_budget=_parse_nonnegative_int(
            env,
            "UNIFIED_KV_RETAINED_PAGE_BUDGET",
            _DEFAULT_RETAINED_PAGE_BUDGET,
        ),
        retained_ttl_events=_parse_nonnegative_int(
            env,
            "UNIFIED_KV_RETAINED_TTL_EVENTS",
            _DEFAULT_RETAINED_TTL_EVENTS,
        ),
        replacement_enabled=_parse_bool(
            env, "UNIFIED_KV_REPLACEMENT_ENABLED", _DEFAULT_REPLACEMENT_ENABLED
        ),
        replacement_scratch_pages=_parse_nonnegative_int(
            env,
            "UNIFIED_KV_REPLACEMENT_SCRATCH_PAGES",
            _DEFAULT_REPLACEMENT_SCRATCH_PAGES,
        ),
        peer_fetch_enabled=peer_fetch_enabled,
        peer_fetch_use_tma=_parse_optional_bool(
            env, "UNIFIED_KV_PEER_FETCH_USE_TMA", default=True
        ),
        record_runtime_metrics=_parse_bool(
            env, "UNIFIED_KV_RECORD_RUNTIME_METRICS", default=False
        ),
        worker_placement_fast_path=_parse_bool(
            env, "UNIFIED_KV_WORKER_PLACEMENT_FAST_PATH", default=True
        ),
        full_cudagraph_decode=_parse_bool(
            env, "UNIFIED_KV_FULL_CUDAGRAPH_DECODE", default=True
        ),
        conserve_pool=conserve_pool,
        row_metadata_max_bytes=(
            _parse_nonnegative_int(env, "UNIFIED_KV_ROW_METADATA_MAX_BYTES", 0)
            if _get(env, "UNIFIED_KV_ROW_METADATA_MAX_BYTES", "")
            else None
        ),
        writeback_descriptor_slots=_parse_positive_int(
            env,
            "UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS",
            _DEFAULT_WRITEBACK_DESCRIPTOR_SLOTS,
        ),
        writeback_scratch_pages=_parse_positive_int(
            env,
            "UNIFIED_KV_WRITEBACK_SCRATCH_PAGES",
            _DEFAULT_WRITEBACK_SCRATCH_PAGES,
        ),
        writeback_entries_per_desc=_parse_positive_int(
            env,
            "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC",
            _DEFAULT_WRITEBACK_ENTRIES_PER_DESC,
        ),
        warm_release_timeout_ms=_parse_positive_int(
            env, "UNIFIED_KV_WARM_RELEASE_TIMEOUT_MS", 5000
        ),
        writeback_drain_timeout_ms=_parse_positive_int(
            env, "UNIFIED_KV_WRITEBACK_DRAIN_TIMEOUT_MS", 2000
        ),
        # 0 = auto from the scheduler's largest decode batch: a fixed cap
        # smaller than the live decode concurrency made the eligibility check
        # reject servable steps (a fault under strict mode).
        staging_max_decode_rows=_parse_nonnegative_int(
            env, "UNIFIED_KV_STAGING_MAX_DECODE_ROWS", 0
        ),
        staging_addressing=cast(
            UnifiedKVStagingAddressing,
            _parse_choice(
                env, "UNIFIED_KV_STAGING_ADDRESSING", "auto", _STAGING_ADDRESSINGS
            ),
        ),
        peer_fetch_copy_mode=_parse_nonnegative_int(
            env, "UNIFIED_KV_PEER_FETCH_COPY_MODE", _DEFAULT_PEER_FETCH_COPY_MODE
        ),
        c4a_bundle_layout=_parse_bool(
            env, "UNIFIED_KV_C4A_BUNDLE_LAYOUT", default=True
        ),
        pp_balanced_window_groups=_parse_bool(
            env, "UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS", default=False
        ),
        producer_region_split=_parse_bool(
            env, "UNIFIED_KV_PRODUCER_REGION_SPLIT", default=True
        ),
        producer_bundle_alloc=_parse_bool(
            env, "UNIFIED_KV_PRODUCER_BUNDLE_ALLOC", default=True
        ),
        producer_c4a_permute=producer_c4a_permute,
        c4a_permute_keys=_parse_choice(
            env,
            "UNIFIED_KV_C4A_PERMUTE_KEYS",
            "swap",
            _C4A_PERMUTE_KEYS_MODES,
        ),
        producer_apc=producer_apc,
        swapped_ring_capacity=_parse_positive_int(
            env, "UNIFIED_KV_SWAPPED_RING_CAPACITY", _DEFAULT_SWAPPED_RING_CAPACITY
        ),
        prefix_cache_ratio=_parse_float(env, "UNIFIED_KV_PREFIX_CACHE_RATIO", 0.0),
        archive_enabled=_parse_bool(env, "UNIFIED_KV_ARCHIVE_ENABLED", default=False),
        archive_timeout_s=_parse_float(env, "UNIFIED_KV_ARCHIVE_TIMEOUT_S", 3.0),
        archive_max_inflight=_parse_positive_int(
            env, "UNIFIED_KV_ARCHIVE_MAX_INFLIGHT", 1
        ),
        archive_max_blocks=_parse_positive_int(
            env, "UNIFIED_KV_ARCHIVE_MAX_BLOCKS", 8192
        ),
        eviction_policy=cast(
            UnifiedKVEvictionPolicy,
            _parse_choice(env, "UNIFIED_KV_EVICTION_POLICY", "lru", _EVICTION_POLICIES),
        ),
        eviction_policy_explicit=bool(_get(env, "UNIFIED_KV_EVICTION_POLICY", "")),
        hot_decay=_parse_float(env, "UNIFIED_KV_HOT_DECAY", 0.7),
        hot_max_swaps=_parse_nonnegative_int(env, "UNIFIED_KV_HOT_MAX_SWAPS", 4),
        hot_threshold_mode=cast(
            UnifiedKVHotThresholdMode,
            _parse_choice(
                env, "UNIFIED_KV_HOT_THRESHOLD_MODE", "relative", _HOT_THRESHOLD_MODES
            ),
        ),
        hot_threshold=_parse_float(env, "UNIFIED_KV_HOT_THRESHOLD", 1.5),
        hot_evict_selected=_parse_bool(
            env, "UNIFIED_KV_HOT_EVICT_SELECTED", default=True
        ),
        token_buffer_slots=_parse_nonnegative_int(
            env, "UNIFIED_KV_TOKEN_BUFFER_SLOTS", 0
        ),
        token_buffer_policy=cast(
            UnifiedKVTokenBufferPolicy,
            _parse_choice(
                env, "UNIFIED_KV_TOKEN_BUFFER_POLICY", "lru", _TOKEN_BUFFER_POLICIES
            ),
        ),
        token_buffer_decay=_parse_float(env, "UNIFIED_KV_TOKEN_BUFFER_DECAY", 0.7),
        token_buffer_min_batch=_parse_nonnegative_int(
            env, "UNIFIED_KV_TOKEN_BUFFER_MIN_BATCH", 0
        ),
        token_buffer_fill=cast(
            UnifiedKVTokenBufferFill,
            _parse_choice(
                env, "UNIFIED_KV_TOKEN_BUFFER_FILL", "auto", _TOKEN_BUFFER_FILLS
            ),
        ),
        apc_restore=apc_restore,
        apc_restore_max_inflight=_parse_positive_int(
            env, "UNIFIED_KV_APC_RESTORE_MAX_INFLIGHT", 64
        ),
        apc_restore_timeout_s=_parse_float(
            env, "UNIFIED_KV_APC_RESTORE_TIMEOUT_S", 10.0
        ),
        store_export=store_export,
        store_generated=_parse_choice(
            env, "UNIFIED_KV_STORE_GENERATED", "auto", _STORE_GENERATED
        ),
        store_export_share=_parse_bool(
            env, "UNIFIED_KV_STORE_EXPORT_SHARE", default=True
        ),
        store_export_sparse_tails=_parse_bool(
            env, "UNIFIED_KV_STORE_EXPORT_SPARSE_TAILS", default=True
        ),
        store_export_tail_segments=_parse_int(
            env, "UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS", 2
        ),
        store_export_at_handoff=store_export_at_handoff,
        store_export_gate_expect_timeout_s=_parse_float(
            env, "UNIFIED_KV_STORE_EXPORT_GATE_EXPECT_TIMEOUT_S", 60.0
        ),
        store_checkpoint_step_write=store_checkpoint_step_write,
        early_peer_fetch_install=_parse_choice(
            env,
            "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL",
            "0",
            _EARLY_PEER_FETCH_INSTALLS,
        ),
        late_recv_poll=_parse_bool(env, "UNIFIED_KV_LATE_RECV_POLL", default=False),
        empty_step_load_wait_ms=_parse_nonnegative_int(
            env, "UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS", 500
        ),
        drain_before_schedule=_parse_bool(
            env, "UNIFIED_KV_DRAIN_BEFORE_SCHEDULE", default=False
        ),
        load_lookahead_steps=_parse_nonnegative_int(
            env, "UNIFIED_KV_LOAD_LOOKAHEAD_STEPS", 0
        ),
        load_lookahead_min_free_blocks=_parse_nonnegative_int(
            env, "UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS", 4096
        ),
        fit_chunks_to_kv=_parse_bool(env, "UNIFIED_KV_FIT_CHUNKS_TO_KV", default=False),
        preempt_resubmit=_parse_bool(env, "UNIFIED_KV_PREEMPT_RESUBMIT", default=True),
        debug_preempt_every=_parse_nonnegative_int(
            env, "UNIFIED_KV_DEBUG_PREEMPT_EVERY", 0
        ),
        load_lookahead_past_compute=_parse_bool(
            env, "UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE", default=False
        ),
        store_lookup_async=_parse_bool(
            env, "UNIFIED_KV_STORE_LOOKUP_ASYNC", default=False
        ),
        store_lookup_prefetch=_parse_bool(
            env, "UNIFIED_KV_STORE_LOOKUP_PREFETCH", default=False
        ),
        store_lookup_refresh_s=_parse_float(
            env, "UNIFIED_KV_STORE_LOOKUP_REFRESH_S", 10.0
        ),
        post_dispatch=_parse_set(env, "UNIFIED_KV_POST_DISPATCH"),
        async_table_commit=async_table_commit,
        consumer_mps=_parse_bool(env, "UNIFIED_KV_CONSUMER_MPS", default=False),
        nvls_multicast=_parse_bool(env, "UNIFIED_KV_NVLS_MULTICAST", default=False),
        nvls_persistent_ctas=_parse_positive_int(env, "UNIFIED_KV_NVLS_CTAS", 3),
        nvls_gather_grace_us=_parse_nonnegative_int(
            env, "UNIFIED_KV_NVLS_GATHER_GRACE_US", 100
        ),
        nvls_num_devices=_parse_nonnegative_int(env, "UNIFIED_KV_NVLS_NUM_DEVICES", 0),
        nvls_sync_topk=_parse_bool(env, "UNIFIED_KV_NVLS_SYNC_TOPK", default=True),
        nvls_p2p_topk=_parse_bool(env, "UNIFIED_KV_NVLS_P2P_TOPK", default=True),
        nvls_skip_slave_indexer=_parse_bool(
            env, "UNIFIED_KV_NVLS_SKIP_SLAVE_INDEXER", default=True
        ),
        nvls_leader_only=_parse_bool(env, "UNIFIED_KV_NVLS_LEADER_ONLY", default=False),
        nvls_hot_wb=_parse_bool(env, "UNIFIED_KV_NVLS_HOT_WB", default=False),
        nvls_hot_wb_ctas=_parse_nonnegative_int(
            env, "UNIFIED_KV_NVLS_HOT_WB_CTAS", 0
        ),
        indexer_batch_split=(
            _parse_bool(env, "UNIFIED_KV_INDEXER_BATCH_SPLIT", default=False)
            if _get(env, "UNIFIED_KV_INDEXER_BATCH_SPLIT", "") != ""
            else _parse_bool(
                env, "VLLM_INDEXER_TP_DECODE_BATCH_SPLIT", default=False
            )
        ),
        indexer_batch_split_min_reqs=_parse_positive_int(
            env, "UNIFIED_KV_INDEXER_BATCH_SPLIT_MIN_REQS", 2
        ),
        indexer_snake_order=_parse_bool(
            env, "UNIFIED_KV_INDEXER_SNAKE_ORDER", default=False
        ),
        mla_batch_split=_parse_bool(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT", default=False
        ),
        mla_batch_split_min_tokens=_parse_positive_int(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS", 10
        ),
        mla_batch_split_group_size=_parse_nonnegative_int(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT_GROUP_SIZE", 0
        ),
        mla_batch_split_p2p=_parse_bool(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT_P2P", default=True
        ),
        mla_batch_split_num_ctas=_parse_positive_int(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT_CTAS", 32
        ),
        mla_batch_split_pdl=_parse_bool(
            env, "UNIFIED_KV_MLA_BATCH_SPLIT_PDL", default=False
        ),
    )
