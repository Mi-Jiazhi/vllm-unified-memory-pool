# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker-local registry for Unified KV staging providers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol

from vllm.v1.unified_kv.policy import is_sparse_main_spec, is_token_sparse_mla_spec
from vllm.v1.unified_kv.replacement import (
    PendingRemapCoordinator,
    ReplacementScratchArena,
    ReplacementWorkerExecutor,
    register_pending_coordinator,
)
from vllm.v1.unified_kv.residency import ResidencyStateStore
from vllm.v1.unified_kv.staging import (
    StagingArena,
    WorkerStagingWorkspace,
    compute_staging_geometry,
    worker_workspace_layout,
)
from vllm.v1.unified_kv.staging_fetch import StagingPageGeometry

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.unified_kv.config import UnifiedKVConfig

logger = logging.getLogger(__name__)


class StagingProviderProtocol(Protocol):
    def submit(self, **kwargs): ...

    def wait(self, prepared) -> None: ...

    def wait_stream(self, prepared) -> None: ...

    def wait_host(self, prepared) -> None: ...

    def copy_staged_page_to_persistent(
        self,
        prepared,
        target_cache,
        target_block_id: int,
        *,
        page_key=None,
    ) -> None: ...

    def lookup_admission_command(self, identity): ...

    def lookup_admission_commands(self, identities): ...

    def record_admission_result(self, result) -> None: ...

    def set_admission_callbacks(
        self,
        *,
        command_lookup=None,
        command_batch_lookup=None,
        result_sink=None,
        candidate_sink=None,
        copy_sink=None,
        retained_sink=None,
        rejected_sink=None,
        duplicate_read_sink=None,
        retained_hit_sink=None,
        retained_release_sink=None,
        backend_duplicate_sink=None,
    ) -> None: ...

    def retain(self, prepared, *, page_key=None): ...

    def lookup_retained(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ): ...

    def retained_candidates(self, fetch_epoch=None): ...

    def release_retained(self, prepared, *, page_key=None) -> int: ...

    def release_retained_page(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> bool: ...

    def copy_retained_page_to_persistent(
        self,
        target_cache,
        target_block_id: int,
        *,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> None: ...

    def release_after_current_stream(self, prepared) -> None: ...

    def abort(self, prepared) -> None: ...


_registry: dict[str, StagingProviderProtocol] = {}
_registered_arena_bytes = 0
_registered_scratch_bytes = 0
_registered_arena: StagingArena | WorkerStagingWorkspace | None = None
_registered_scratch: ReplacementScratchArena | None = None


# UKV_MAX_PAGES_PER_REQUEST in the peer-fetch engine and kMaxPages in the
# worker LRU, which ignores pages beyond it.
_MAX_PAGES_PER_REQUEST = 16384


def _is_staged_spec(spec) -> bool:
    """DeepSeek V4 stages every C4 layer; other sparse models their main cache."""
    return getattr(spec, "compress_ratio", 1) == 4 or is_sparse_main_spec(spec)


def _resolve_staging_units(
    units: int, partitions: int, staged_specs, *, token_staging: bool = False
) -> int:
    """Worker workspace partitions for ``UNIFIED_KV_STAGING_UNITS`` (0: auto).

    Only the page-addressed sparse MLA split decoder sizes its claims to the
    step, so only it gets finer partitions by default: two per event, which
    keeps a typical step's run-ahead at twice the event count in the same
    memory.
    """
    if units:
        return units
    if (
        not token_staging
        and partitions > 1
        and all(is_token_sparse_mla_spec(s) for s in staged_specs)
    ):
        return 2 * partitions
    return partitions


def resolve_staging_index_topk(hf_text_config, tensor_parallel_size: int) -> int:
    """Return the most pages one decode query row of a partial layer selects.

    Token-level sparse MLA exposes ``index_topk``; block-sparse attention
    selects ``sparse_topk_blocks`` pages for each index head local to the rank.
    """
    index_topk = getattr(hf_text_config, "index_topk", None)
    if index_topk is not None:
        return int(index_topk)
    sparse_cfg = getattr(hf_text_config, "sparse_attention_config", None)
    if sparse_cfg is None:
        raise ValueError(
            "Unified KV partial residency needs index_topk or "
            "sparse_attention_config to size the staging arena."
        )
    local_heads = max(1, sparse_cfg["sparse_num_index_heads"] // tensor_parallel_size)
    return int(sparse_cfg["sparse_topk_blocks"]) * local_heads


def get_registered_staging_bytes() -> int:
    """Return bytes reserved by registered Unified KV staging arenas."""
    return _registered_arena_bytes


def get_registered_replacement_scratch_bytes() -> int:
    """Return bytes reserved by registered replacement scratch arenas."""
    return _registered_scratch_bytes


def resolve_staging_decode_rows(vllm_config: VllmConfig) -> int:
    """Return the decode requests the staging arena must cover.

    UNIFIED_KV_STAGING_MAX_DECODE_ROWS when set, else the largest decode batch
    the scheduler may admit. CUDA graph padding is not counted: each step's
    eligibility bound sums the real requests' own pages or rows, and a padded
    request has none. The memory reservation and the registered arena must
    both size from this, or the reservation under-counts.
    """
    from vllm.v1.unified_kv.config import get_unified_kv_config

    configured = get_unified_kv_config().staging_max_decode_rows
    if configured:
        return configured
    scheduler_config = vllm_config.scheduler_config
    return max(
        1,
        min(
            scheduler_config.max_num_seqs,
            scheduler_config.max_num_batched_tokens
            // (1 + vllm_config.num_speculative_tokens),
        ),
    )


def staging_addressing_kwargs(config) -> dict[str, Any]:
    """compute_staging_geometry's addressing arguments for ``config``; the
    registration and the reservation estimate must pass the same ones."""
    if config is None or not getattr(config, "token_staging", False):
        return {}
    return {
        "addressing": "token",
        "full_pages_per_request": config.hot_max_swaps,
    }


def auto_staging_addressing(
    config: UnifiedKVConfig, kv_cache_specs: Iterable[object]
) -> tuple[str, str, str | None]:
    """Resolve ``staging_addressing="auto"`` for one consumer worker.

    DeepSeek V4 and sub-64-token fp8_ds_mla sparse MLA layers stage
    token-addressed when the prerequisites hold, switching an unset eviction
    policy to hot; everything else stays page-addressed.

    Returns:
        ``(staging_addressing, eviction_policy, reason)``; ``reason`` says why
        an eligible consumer stays page-addressed, else None.
    """
    from vllm.v1.unified_kv.peer_fetch import (
        _ROW_ENGINE_LAYOUTS,
        ROW_LAYOUT_DSV4,
    )
    from vllm.v1.unified_kv.token_buffer import row_layout_for_spec

    if config.staging_addressing != "auto":
        return config.staging_addressing, config.eviction_policy, None
    main_specs = [spec for spec in kv_cache_specs if is_sparse_main_spec(spec)]
    if not main_specs:
        return "page", config.eviction_policy, None
    is_dsv4 = all(
        getattr(spec, "model_version", None) == "deepseek_v4" for spec in main_specs
    )
    is_sub64_mla = not is_dsv4 and all(
        getattr(spec, "model_version", None) is None
        and int(spec.storage_block_size) != 64
        and row_layout_for_spec(spec) is not None
        and (int(spec.storage_block_size), *row_layout_for_spec(spec))
        in _ROW_ENGINE_LAYOUTS
        for spec in main_specs
    )
    if not (is_dsv4 or is_sub64_mla):
        return "page", config.eviction_policy, None
    policy = config.eviction_policy if config.eviction_policy_explicit else "hot"
    missing = config.token_staging_missing(policy)
    if config.peer_fetch_use_tma is False:
        missing.append("UNIFIED_KV_PEER_FETCH_USE_TMA=1")
    if is_dsv4 and any(
        int(spec.storage_block_size) != ROW_LAYOUT_DSV4[0] for spec in main_specs
    ):
        missing.append(f"UNIFIED_KV_CSA_STORAGE_PAGE_SIZE={ROW_LAYOUT_DSV4[0]}")
    if missing:
        return "page", config.eviction_policy, ", ".join(missing)
    return "token", policy, None


def resolve_staging_addressing(kv_cache_specs: Mapping[str, object]) -> None:
    """Fix this worker's ``staging_addressing="auto"`` for the process.

    Every reader (the memory reservation, the worker LRU, the peer-fetch
    registration, the arena, the decode path) sees the resolved config, so
    this runs before the first of them. A no-op once resolved, on producers
    and without split attention.
    """
    from vllm.v1.unified_kv.config import (
        get_unified_kv_config,
        override_unified_kv_config,
    )

    config = get_unified_kv_config()
    if (
        config.staging_addressing != "auto"
        or config.role != "consumer"
        or not config.split_attention_enabled
    ):
        return
    addressing, policy, reason = auto_staging_addressing(
        config, kv_cache_specs.values()
    )
    if reason is not None:
        logger.warning(
            "Unified KV staging stays page-addressed on DeepSeek V4: token "
            "addressing needs %s. Set UNIFIED_KV_STAGING_ADDRESSING=page to "
            "silence this.",
            reason,
        )
    override_unified_kv_config(staging_addressing=addressing, eviction_policy=policy)
    logger.info(
        "Unified KV staging addressing auto -> %s, eviction policy %s.",
        addressing,
        policy,
    )


def estimate_csa_staging_reserved_bytes(
    *,
    kv_cache_specs: Mapping[str, object],
    max_model_len: int,
    index_topk: int,
    staging_max_bytes: int | None,
    max_decode_rows: int = 16,
    num_speculative_tokens: int = 0,
    replacement_enabled: bool = False,
    replacement_scratch_pages: int = 0,
    partitions: int = 1,
    units: int = 0,
    addressing: dict[str, Any] | None = None,
) -> int:
    """Estimate Unified KV staging bytes before KV-cache allocation.

    The GPU worker calls this during memory profiling, before a staging arena
    exists.  It must therefore reproduce the shared-arena geometry calculation
    without consulting the runtime registry.

    Args:
        partitions: Per-event partitions the worker workspace will be
            multi-buffered into, which multiplies the arena. Pass 1 for the
            non-worker placement path, which does not partition. Omitting it
            is what made this estimate under-count by (N-1) arenas: the
            reservation is subtracted from the KV-cache budget, so the
            unreserved remainder was taken from memory already handed to the
            KV cache.
        units: Partitions the worker workspace is split into (0: auto, see
            :func:`_resolve_staging_units`).
        addressing: :func:`staging_addressing_kwargs` of the registration.
    """
    if partitions < 1:
        raise ValueError(f"partitions must be positive, got {partitions}.")
    c4a_specs: list[Any] = [
        spec for spec in kv_cache_specs.values() if _is_staged_spec(spec)
    ]
    if not c4a_specs:
        return 0

    slot_bytes = max(int(spec.page_size_bytes) for spec in c4a_specs)
    storage_block_size = min(int(spec.storage_block_size) for spec in c4a_specs)
    csa_main_block_size = min(int(spec.block_size) for spec in c4a_specs)
    geometry = compute_staging_geometry(
        page_bytes=slot_bytes,
        storage_block_size=storage_block_size,
        csa_main_block_size=csa_main_block_size,
        max_model_len=max_model_len,
        index_topk=index_topk,
        staging_max_bytes=staging_max_bytes,
        max_decode_rows=max_decode_rows,
        num_speculative_tokens=num_speculative_tokens,
        **(addressing or {}),
    )
    scratch_bytes = 0
    if replacement_enabled:
        token_bytes = max(
            int(spec.real_page_size_bytes) // int(spec.storage_block_size)
            for spec in c4a_specs
        )
        scratch_bytes = replacement_scratch_pages * storage_block_size * token_bytes
    if partitions == 1 and not units:
        return geometry.total_bytes + scratch_bytes
    workspace_pages, _ = worker_workspace_layout(
        geometry.capacity_pages,
        partitions,
        _resolve_staging_units(
            units,
            partitions,
            c4a_specs,
            token_staging=bool(addressing and addressing.get("addressing") == "token"),
        ),
    )
    return workspace_pages * geometry.page_bytes + scratch_bytes


def register_staging_provider(
    layer_name: str,
    provider: StagingProviderProtocol,
    *,
    command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
    | None = None,
    command_batch_lookup: Callable[[list[tuple]], list[Any | None]] | None = None,
    result_sink: Callable[[Any], None] | None = None,
    candidate_sink: Callable[[Any], None] | None = None,
    copy_sink: Callable[[int], None] | None = None,
    retained_sink: Callable[[int, int], None] | None = None,
    rejected_sink: Callable[[int], None] | None = None,
    duplicate_read_sink: Callable[[int], None] | None = None,
    retained_hit_sink: Callable[[int], None] | None = None,
    retained_release_sink: Callable[[int], None] | None = None,
    backend_duplicate_sink: Callable[[int], None] | None = None,
) -> None:
    if any(
        callback is not None
        for callback in (
            command_lookup,
            command_batch_lookup,
            result_sink,
            candidate_sink,
            copy_sink,
            retained_sink,
            rejected_sink,
            duplicate_read_sink,
            retained_hit_sink,
            retained_release_sink,
        )
    ):
        set_callbacks = getattr(provider, "set_admission_callbacks", None)
        if set_callbacks is None:
            raise TypeError(
                "Staging providers with admission callbacks must expose "
                "set_admission_callbacks."
            )
        callback_kwargs = {
            "command_lookup": command_lookup,
            "command_batch_lookup": command_batch_lookup,
            "result_sink": result_sink,
        }
        if any(
            callback is not None
            for callback in (
                candidate_sink,
                copy_sink,
                retained_sink,
                rejected_sink,
                duplicate_read_sink,
                retained_hit_sink,
                retained_release_sink,
            )
        ):
            callback_kwargs.update(
                candidate_sink=candidate_sink,
                copy_sink=copy_sink,
                retained_sink=retained_sink,
                rejected_sink=rejected_sink,
                duplicate_read_sink=duplicate_read_sink,
                retained_hit_sink=retained_hit_sink,
                retained_release_sink=retained_release_sink,
                backend_duplicate_sink=backend_duplicate_sink,
            )
        set_callbacks(**callback_kwargs)
    if layer_name in _registry:
        logger.warning(
            "Staging provider already registered for %s; replacing.", layer_name
        )
        slot = getattr(_registry[layer_name], "publish_flag_slot", -1)
        if slot < 0:
            slot = len(_registry) - 1
    else:
        slot = len(_registry)
    _registry[layer_name] = provider
    # Publish-flag slot by registration order: consumer-local, fixed before
    # the first fused capture, independent of the producer's negotiated
    # layer ordinals.
    provider.publish_flag_slot = slot


def publish_flag_slot_count() -> int:
    """Number of registered providers = publish-flag slots needed.

    Slot indices are a consumer-local concern (the flag orders the local
    publish thread against the local fused graph), so they follow provider
    registration order rather than the negotiated producer layer ordinals —
    which need not exist yet when the fused graphs are captured.
    """
    return len(_registry)


def staging_provider_names() -> list[str]:
    """Layer names with a staging provider, in registration order."""
    return list(_registry)


def has_staging_provider(layer_name: str) -> bool:
    return layer_name in _registry


def get_staging_provider(layer_name: str) -> StagingProviderProtocol:
    provider = _registry.get(layer_name)
    if provider is None:
        raise RuntimeError(
            f"No Unified KV staging provider is registered for layer "
            f"{layer_name!r}. The worker must register a connector-backed "
            "provider before partial residency is used."
        )
    return provider


def lookup_retained_staging(
    *,
    layer_name: str,
    request_id: str,
    logical_page_id: int,
    fetch_epoch: int,
    request_generation: int = 0,
) -> int:
    """Resolve a retained slot through the layer-safe provider registry."""
    return get_staging_provider(layer_name).lookup_retained(
        request_id, logical_page_id, fetch_epoch, request_generation
    )


def release_retained_staging(
    *,
    layer_name: str,
    request_id: str,
    logical_page_id: int,
    fetch_epoch: int,
    request_generation: int = 0,
) -> bool:
    """Release a retained slot through the layer-safe provider registry."""
    return get_staging_provider(layer_name).release_retained_page(
        request_id, logical_page_id, fetch_epoch, request_generation
    )


def release_retained_staging_requests(
    request_ids: set[str] | set[tuple[str, int]],
) -> int:
    """Release retained pages by request ID or exact request generation."""
    released = 0
    for provider in tuple(_registry.values()):
        for entry in provider.retained_candidates():
            generation = getattr(entry.key, "request_generation", 0)
            identity = (entry.key.request_id, generation)
            if entry.key.request_id not in request_ids and identity not in request_ids:
                continue
            if generation:
                released_page = provider.release_retained_page(
                    entry.key.request_id,
                    entry.key.logical_page_id,
                    entry.key.fetch_epoch,
                    generation,
                )
            else:
                released_page = provider.release_retained_page(
                    entry.key.request_id,
                    entry.key.logical_page_id,
                    entry.key.fetch_epoch,
                )
            if released_page:
                released += 1
    return released


def clear_staging_providers() -> None:
    global _registered_arena_bytes, _registered_scratch_bytes
    global _registered_arena, _registered_scratch
    _registry.clear()
    _registered_arena_bytes = 0
    _registered_scratch_bytes = 0
    _registered_arena = None
    _registered_scratch = None


def _create_pending_remap_coordinator(
    session,
    *,
    storage_block_size,
    device,
    native_ledger=False,
    task_capacity=32,
    completion_capacity=64,
) -> PendingRemapCoordinator:
    from vllm.v1.unified_kv.peer_fetch import _WRITEBACK_BINDING_LOCK

    with _WRITEBACK_BINDING_LOCK:
        if getattr(session, "_native_writeback_ledger", None) is not None:
            raise RuntimeError("session already has a native writeback ledger")
        if getattr(session, "_native_writeback_binding", False):
            raise RuntimeError("native writeback ledger binding is in progress")
        if native_ledger and getattr(session, "_reference_writeback_bound", False):
            raise RuntimeError("session already has a reference writeback coordinator")
        if getattr(session, "_closed", False):
            raise RuntimeError("writeback session is not open")
        buffer = session.writeback_scratch_cache()
        scratch = ReplacementScratchArena(
            num_slots=session.writeback_scratch_pages,
            storage_block_size=storage_block_size,
            payload_width=int(buffer.shape[-1]),
            device=device,
            buffer=buffer,
        )
        coordinator = PendingRemapCoordinator(scratch)
        if native_ledger:
            session._bind_native_writeback_ledger(
                coordinator,
                task_capacity=task_capacity,
                completion_capacity=completion_capacity,
            )
        else:
            session._reference_writeback_bound = True
        # Terminal notifications must see every coordinator's in-flight work.
        register_pending_coordinator(coordinator)
        return coordinator


def register_csa_staging_providers(
    *,
    csa_groups: list,
    kv_caches: dict[str, object],
    connector,
    max_model_len: int,
    index_topk: int,
    staging_max_bytes: int | None,
    max_decode_rows: int = 16,
    retained_page_budget: int = 0,
    retained_ttl_events: int = 0,
    replacement_enabled: bool = False,
    replacement_scratch_pages: int = 0,
    command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
    | None = None,
    command_batch_lookup: Callable[[list[tuple]], list[Any | None]] | None = None,
    result_sink: Callable[[Any], None] | None = None,
    copy_sink: Callable[[int], None] | None = None,
    retained_sink: Callable[[int, int], None] | None = None,
    rejected_sink: Callable[[int], None] | None = None,
    duplicate_read_sink: Callable[[int], None] | None = None,
    retained_hit_sink: Callable[[int], None] | None = None,
    retained_release_sink: Callable[[int], None] | None = None,
    backend_duplicate_sink: Callable[[int], None] | None = None,
    retention_enabled: bool = True,
    worker_page_placement: bool = False,
    num_speculative_tokens: int = 0,
    shared_kv_cache_layers: Mapping[str, str] | None = None,
) -> int:
    """Register one lightweight provider per C4A layer over one shared arena.

    ``shared_kv_cache_layers`` maps a cross-layer KV-sharing layer to the
    anchor layer whose cache it reads. Such a layer gets its own provider and
    staging partition, but fetches the anchor's producer rows and shares the
    anchor's token-buffer directory.
    """
    from vllm.v1.unified_kv.config import get_unified_kv_config
    from vllm.v1.unified_kv.staging_provider import UnifiedKVStagingProvider

    if worker_page_placement and retention_enabled:
        raise ValueError("Worker page placement requires retention_enabled=False.")

    layer_specs: list[tuple[object, str, object]] = []
    for group in csa_groups:
        spec = group.kv_cache_spec
        if not _is_staged_spec(spec):
            continue
        for layer_name in group.layer_names:
            pool = kv_caches.get(layer_name)
            if pool is not None:
                layer_specs.append((group, layer_name, pool))
    if not layer_specs:
        return 0

    _, _, first_pool = layer_specs[0]
    slot_bytes = max(
        int(group.kv_cache_spec.page_size_bytes) for group, _, _ in layer_specs
    )
    storage_block_size = min(
        int(group.kv_cache_spec.storage_block_size) for group, _, _ in layer_specs
    )
    csa_main_block_size = min(
        int(group.kv_cache_spec.block_size) for group, _, _ in layer_specs
    )
    max_logical_pages = -(-max_model_len // csa_main_block_size)
    if max_logical_pages > _MAX_PAGES_PER_REQUEST:
        raise ValueError(
            f"max_model_len={max_model_len} spans {max_logical_pages} pages of "
            f"{csa_main_block_size} tokens; Unified KV partial residency tracks "
            f"at most {_MAX_PAGES_PER_REQUEST} pages per request."
        )
    # Only the worker workspace stages token-addressed (the config requires
    # worker placement for it).
    unified_config = get_unified_kv_config() if worker_page_placement else None
    if getattr(unified_config, "token_staging", False):
        from vllm.v1.unified_kv.peer_fetch import _ROW_ENGINE_LAYOUTS
        from vllm.v1.unified_kv.token_buffer import row_layout_for_spec

        # The copy engine stages the sparse main caches only (the DeepSeek
        # V4 C4 indexer caches register here too, but are never fetched).
        for group, _, _ in layer_specs:
            if not is_sparse_main_spec(group.kv_cache_spec):
                continue
            token_layout = row_layout_for_spec(group.kv_cache_spec)
            if (
                token_layout is None
                or (int(group.kv_cache_spec.storage_block_size), *token_layout)
                not in _ROW_ENGINE_LAYOUTS
            ):
                raise ValueError(
                    "UNIFIED_KV_STAGING_ADDRESSING=token requires a supported "
                    "copy_mode 9 row-engine page layout."
                )
    geometry = compute_staging_geometry(
        page_bytes=slot_bytes,
        storage_block_size=storage_block_size,
        csa_main_block_size=csa_main_block_size,
        max_model_len=max_model_len,
        index_topk=index_topk,
        staging_max_bytes=staging_max_bytes,
        max_decode_rows=max_decode_rows,
        num_speculative_tokens=num_speculative_tokens,
        **staging_addressing_kwargs(unified_config),
    )
    # The arena is reused sequentially by CSA layers.  Its capacity only needs
    # to cover one layer event, not the entire configured byte cap.  Keeping
    # ``required_pages`` here is the sizing invariant; the byte cap remains an
    # upper bound and is used only to reject an undersized configuration.
    global _registered_arena_bytes, _registered_scratch_bytes
    global _registered_arena, _registered_scratch
    if _registered_arena is not None:
        registered_worker_placement = isinstance(
            _registered_arena, WorkerStagingWorkspace
        )
        if registered_worker_placement != worker_page_placement:
            raise RuntimeError(
                "Unified KV staging providers are already registered with a "
                "different page-placement mode. Clear the registry before "
                "switching modes."
            )
    elif worker_page_placement:
        # Multi-buffer the workspace: the buffer holds N per-event partitions
        # so layer i's fetch only waits for layer i-N's admission copies, not
        # layer i-1's. Slot ids stay absolute over the whole buffer, keeping
        # NIXL descriptors and the peer-fetch IPC region unchanged.
        #
        # The count comes from the config rather than the environment so that
        # estimate_csa_staging_reserved_bytes below reserves against the same
        # number; reading it twice from two places is how the reservation came
        # to under-count by (N-1) arenas.
        config = get_unified_kv_config()
        staged_specs = [group.kv_cache_spec for group, _, _ in layer_specs]
        workspace_pages, units = worker_workspace_layout(
            geometry.capacity_pages,
            config.staging_partitions,
            _resolve_staging_units(
                config.staging_units,
                config.staging_partitions,
                staged_specs,
                token_staging=geometry.token_rows,
            ),
        )
        if units * geometry.capacity_pages > workspace_pages and (
            geometry.token_rows
            or not all(is_token_sparse_mla_spec(spec) for spec in staged_specs)
        ):
            # Only the sparse MLA split decoder sizes its claims; the other
            # staged decoders assume one partition holds any event.
            raise ValueError(
                "UNIFIED_KV_STAGING_UNITS above UNIFIED_KV_STAGING_PARTITIONS "
                "is supported by the DeepSeek V3.2 sparse MLA decoder with "
                "page-addressed staging only."
            )
        workspace_geometry = replace(geometry, capacity_pages=workspace_pages)
        vmm_buffer = None
        vmm_alloc_bytes = 0
        if config.nvls_multicast:
            # Route 2: staging must be CUDA-VMM physical memory so it can be
            # bound into a Hopper multicast object. Logical shape is unchanged.
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
                unified_kv_mps_worker as _mps_worker,
            )

            ext = _mps_worker.load_extension()
            device_idx = int(first_pool.device.index)
            if not hasattr(ext, "alloc_vmm_staging") or not ext.nvls_supported(
                device_idx
            ):
                raise RuntimeError(
                    "UNIFIED_KV_NVLS_MULTICAST=1 requires an extension built "
                    "with NVLS VMM helpers on a multicast-capable GPU."
                )
            logical_bytes = workspace_geometry.total_bytes
            # num_mc_devices sizes the allocation to multicast granularity;
            # 1+tp is resolved later at registration, so over-approximate with
            # the configured value or a safe 8-GPU default.
            num_mc = int(config.nvls_num_devices) or 8
            flat, vmm_alloc_bytes = ext.alloc_vmm_staging(
                logical_bytes, device_idx, num_mc
            )
            vmm_buffer = flat.view(
                workspace_geometry.capacity_pages, workspace_geometry.page_bytes
            )
            logger.info(
                "Unified KV NVLS VMM staging: logical=%dB alloc=%dB device=%s "
                "mc_granularity_devices=%d",
                logical_bytes,
                vmm_alloc_bytes,
                first_pool.device,
                num_mc,
            )
            if config.nvls_sync_topk and config.nvls_p2p_topk:
                from vllm.distributed.parallel_state import get_tp_group
                from vllm.v1.unified_kv.nvls_p2p_bcast import ensure_nvls_p2p_bcast

                ensure_nvls_p2p_bcast(get_tp_group())
        _registered_arena = WorkerStagingWorkspace(
            workspace_geometry,
            device=first_pool.device,
            partitions=units,
            allocate=vmm_buffer is None,
            buffer=vmm_buffer,
            vmm_alloc_bytes=int(vmm_alloc_bytes),
        )
        if vmm_buffer is not None and _registered_arena.buffer is not None:
            # PeerFetchSession only receives the tensor; stash the rounded
            # multicast allocation size where registration can find it.
            _registered_arena.buffer.ukv_vmm_alloc_bytes = int(vmm_alloc_bytes)  # type: ignore[attr-defined]
    else:
        _registered_arena = StagingArena(
            geometry,
            device=first_pool.device,
            retained_max_pages=retained_page_budget,
            retained_ttl_events=retained_ttl_events,
        )
    arena = _registered_arena
    if replacement_enabled and not worker_page_placement:
        if _registered_scratch is None:
            _registered_scratch = ReplacementScratchArena(
                num_slots=replacement_scratch_pages,
                storage_block_size=storage_block_size,
                device=first_pool.device,
            )
        scratch = _registered_scratch
    else:
        scratch = None
    pending_remap_coordinator = None
    layer_residency_stores = (
        {}
        if worker_page_placement
        else {layer_name: ResidencyStateStore() for _, layer_name, _ in layer_specs}
    )

    layer_geometries: dict[str, StagingPageGeometry] = {}
    for group, layer_name, pool in layer_specs:
        spec = group.kv_cache_spec
        if pool.device != first_pool.device:
            raise RuntimeError("Unified KV C4A layers must share one decode device.")
        layer_geometries[layer_name] = StagingPageGeometry(
            storage_block_size=int(spec.storage_block_size),
            payload_bytes=int(spec.real_page_size_bytes),
            source_slot_bytes=int(spec.page_size_bytes),
            destination_slot_bytes=slot_bytes,
        )

    fetch_backend = connector.create_unified_kv_staging_fetch_backend(
        arena=arena,
        layer_geometries=layer_geometries,
    )
    if fetch_backend is None:
        raise RuntimeError(
            "Unified KV partial residency requires a connector-backed staging "
            f"fetch backend; {type(connector).__name__} does not provide one."
        )

    registered = 0
    # §12/§14: the GPU-driven miss-page path is a property of the backend and the
    # negotiated peer, so it is resolved once and shared by every layer over this
    # arena; a backend that does not offer one simply leaves it unset. The copy
    # engine resolves logical pages against one KV group's rows, so a session can
    # only exist when these layers share a group.
    peer_fetch_session = None
    peer_fetch_request_ids = None
    session_factory = getattr(fetch_backend, "create_peer_fetch_session", None)
    target_page = get_unified_kv_config().csa_storage_page_size
    # Only the partial-residency layers (the configured CSA storage page) join the
    # fast path; full-attention caches at the default page keep the host path.
    # Those partial-residency layers keep their own logical->physical block
    # tables (per-group tables landed with the stacked C4A families), but the
    # tables draw from one shared block supply: a request's k-th resident page
    # is the same physical block for every layer, at that layer's own offset
    # inside it. The single-slot FetchRequest therefore binds one
    # representative namespace whose rows are installed into the producer's
    # per-request table, and each layer fetches through its own layer_index
    # selecting the per-layer offset within that shared block.
    fast_namespaces = {
        group.kv_cache_group_id
        for group, layer_name, _ in layer_specs
        if layer_geometries[layer_name].storage_block_size == target_page
    } or {group.kv_cache_group_id for group, _, _ in layer_specs}
    if session_factory is not None and fast_namespaces:
        representative_ns = min(fast_namespaces)
        peer_fetch_session = session_factory(namespace_id=representative_ns)
        if peer_fetch_session is not None:
            peer_fetch_request_ids = fetch_backend.peer_fetch_request_ids
    if get_unified_kv_config().conserve_pool and worker_page_placement:
        if peer_fetch_session is None:
            raise RuntimeError(
                "Unified KV conservation requires a peer-fetch session before "
                "registering worker placement."
            )
        pending_remap_coordinator = _create_pending_remap_coordinator(
            peer_fetch_session,
            storage_block_size=storage_block_size,
            device=first_pool.device,
            # The native ledger is the resource authority for this session: it
            # owns scratch, descriptor reservations, pins and the completion
            # records, so the Python reference path must not also allocate them.
            native_ledger=True,
        )
    kv_anchor = dict(shared_kv_cache_layers or {})
    for group, layer_name, _ in layer_specs:
        provider = UnifiedKVStagingProvider(
            arena=arena,
            fetch_backend=fetch_backend,
            layer_name=layer_name,
            remote_layer_name=kv_anchor.get(layer_name),
            namespace_id=group.kv_cache_group_id,
            geometry=layer_geometries[layer_name],
            residency_store=layer_residency_stores.get(layer_name),
            command_lookup=None if worker_page_placement else command_lookup,
            command_batch_lookup=(
                None if worker_page_placement else command_batch_lookup
            ),
            result_sink=None if worker_page_placement else result_sink,
            copy_sink=copy_sink,
            retained_sink=retained_sink,
            rejected_sink=rejected_sink,
            duplicate_read_sink=duplicate_read_sink,
            retained_hit_sink=retained_hit_sink,
            retained_release_sink=retained_release_sink,
            backend_duplicate_sink=backend_duplicate_sink,
            replacement_executor=(
                ReplacementWorkerExecutor(scratch, layer_name=layer_name)
                if scratch is not None and not worker_page_placement
                else None
            ),
            pending_remap_coordinator=pending_remap_coordinator,
            retention_enabled=retention_enabled,
        )
        if not worker_page_placement:
            candidate_sink = getattr(
                connector, "record_unified_kv_staged_candidate", None
            )
            if candidate_sink is not None:
                provider.set_staged_candidate_sink(candidate_sink)
            candidate_batch_sink = getattr(
                connector, "record_unified_kv_staged_candidates", None
            )
            if candidate_batch_sink is not None:
                provider.set_staged_candidate_batch_sink(candidate_batch_sink)
        if peer_fetch_session is not None and (
            layer_geometries[layer_name].storage_block_size
            == peer_fetch_session.geometry.storage_block_size
        ):
            provider.set_peer_fetch(
                peer_fetch_session,
                request_id_lookup=peer_fetch_request_ids,
                host_request_id_lookup=getattr(
                    fetch_backend, "peer_fetch_request_id_host", None
                ),
                producer_slot_lookup=getattr(
                    fetch_backend, "peer_fetch_producer_slots", None
                ),
            )
        register_staging_provider(layer_name, provider)
        registered += 1
        if registered == 1 and geometry.token_rows:
            # The plan buffers are shared by every layer over the arena.
            provider.preallocate_plan_buffers(first_pool.device)
    if get_unified_kv_config().token_buffer_enabled:
        from vllm.v1.unified_kv.token_buffer import register_token_buffer_layer

        # DeepSeek V4 registers its CSA layers at model construction. The
        # sparse MLA split decoder is built on its first decode, after the
        # buffer directory is sized, so its layers register here.
        from vllm.v1.unified_kv.token_buffer import alias_token_buffer_layer

        # Anchors first, so a sharing layer can alias an already-assigned
        # ordinal regardless of the layer order in the group.
        for group, layer_name, _ in layer_specs:
            if is_token_sparse_mla_spec(group.kv_cache_spec) and (
                layer_name not in kv_anchor
            ):
                register_token_buffer_layer(layer_name)
        for group, layer_name, _ in layer_specs:
            anchor = kv_anchor.get(layer_name)
            if anchor is not None and is_token_sparse_mla_spec(group.kv_cache_spec):
                # The 10 layers share one physical KV, so one hot-token
                # directory serves them all and any fill warms the rest.
                alias_token_buffer_layer(layer_name, anchor)
    # Registration is repeated during profiling/warmup.  The registry owns
    # one shared arena for the current KV-cache initialization, so account the
    # current allocation rather than accumulating stale generations.
    _registered_arena_bytes = arena.total_bytes
    _registered_scratch_bytes = 0
    if scratch is not None:
        _registered_scratch_bytes = scratch.total_bytes
    if isinstance(arena, StagingArena):
        arena.set_retained_eviction_sink(
            lambda entry: _registry[entry.key.layer_name].evict_retained(entry)
        )
    logger.info(
        "Registered %d Unified KV C4A staging providers over one %s-addressed "
        "arena: %d decode rows x %d %s, %.1f MiB per event, %.1f MiB total "
        "(%d partitions).",
        registered,
        geometry.addressing,
        max_decode_rows,
        geometry.max_rows_per_request
        if geometry.token_rows
        else geometry.max_pages_per_request,
        "rows" if geometry.token_rows else "pages",
        geometry.total_bytes / (1 << 20),
        arena.total_bytes / (1 << 20),
        getattr(arena, "partitions", 1),
    )
    return registered
