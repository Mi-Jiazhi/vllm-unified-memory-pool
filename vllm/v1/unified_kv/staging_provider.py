# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Arena ownership and connector-neutral fetch wiring for split attention."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.v1.unified_kv.replacement import (
    ReplacementTransaction,
    ReplacementTransactionKey,
    ReplacementWorkerExecutor,
)
from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyStateStore,
)
from vllm.v1.unified_kv.split_attention import (
    UNSELECTED_SLOT,
    compact_selected_slots,
)
from vllm.v1.unified_kv.staging import (
    NO_STAGING_SLOT,
    RetainedCapacityError,
    RetainedStagingEntry,
    StagingArena,
)
from vllm.v1.unified_kv.staging_fetch import (
    StagingFetchTicket,
    StagingPageGeometry,
    StagingPageRequest,
    UnifiedKVStagingFetchBackend,
)


def _load_unified_kv_staging_op() -> None:
    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "unified_kv_staging_plan"):
        return
    package_dir = Path(__file__).resolve().parents[2]
    for library_path in (
        package_dir / "_unified_kv_staging.abi3.so",
        package_dir / "_unified_kv_staging.so",
    ):
        if library_path.is_file():
            torch.ops.load_library(str(library_path))
            return


_load_unified_kv_staging_op()


@dataclass
class PreparedStagingFetch:
    staging_cache: torch.Tensor
    remote_indices: torch.Tensor
    remote_lens: torch.Tensor
    ticket: StagingFetchTicket
    namespace_id: int
    fetch_epoch: int
    page_keys: tuple[ResidencyKey, ...] = ()
    staged: bool = False
    released: bool = False
    # Explicit page-to-arena-slot ownership.  ``remote_indices`` is a
    # flattened token-index mapping and must never be used as a copy source.
    page_slots: tuple[tuple[ResidencyKey, int], ...] = ()
    page_fetch_epochs: tuple[tuple[ResidencyKey, int], ...] = ()
    page_fetch_epoch_map: dict[ResidencyKey, int] = field(
        default_factory=dict, repr=False
    )
    fetched_page_keys: tuple[ResidencyKey, ...] = ()
    layer_name: str = ""
    retained_page_keys: tuple[ResidencyKey, ...] = ()
    reused_retained_page_keys: tuple[ResidencyKey, ...] = ()


class _CompletedStagingFetchTicket:
    """No-op ticket for a fetch satisfied entirely by retained pages."""

    def wait(self, timeout_s=None) -> None:
        del timeout_s

    def close(self) -> None:
        pass


def _python_unified_kv_staging_plan(
    selected_token_pages: torch.Tensor, token_request_ordinals: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = selected_token_pages.tolist()
    ordinals = token_request_ordinals.tolist()
    sorted_pages = sorted(
        {(ordinals[token_row], page_id) for token_row, page_id in selected}
    )
    first_position: dict[int, int] = {}
    for position, (token_row, _) in enumerate(selected):
        request_ordinal = ordinals[token_row]
        first_position.setdefault(request_ordinal, position)
    request_order = sorted(
        first_position, key=lambda ordinal: (first_position[ordinal], ordinal)
    )
    pages = [
        (request_ordinal, page_id)
        for request_ordinal in request_order
        for page_request_ordinal, page_id in sorted_pages
        if page_request_ordinal == request_ordinal
    ]
    output_index = {page: index for index, page in enumerate(pages)}
    selected_to_unique = [
        output_index[(ordinals[token_row], page_id)] for token_row, page_id in selected
    ]
    return (
        torch.tensor(pages, dtype=torch.int64).view(-1, 2),
        torch.tensor(selected_to_unique, dtype=torch.int64),
    )


def _unified_kv_staging_plan(
    selected_token_pages: torch.Tensor, token_request_ordinals: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "unified_kv_staging_plan"):
        return torch.ops._C.unified_kv_staging_plan(
            selected_token_pages, token_request_ordinals
        )
    return _python_unified_kv_staging_plan(selected_token_pages, token_request_ordinals)


def copy_staged_page_to_persistent(
    prepared: PreparedStagingFetch,
    target_cache: torch.Tensor,
    target_block_id: int,
    layer_name: str,
    *,
    page_key: ResidencyKey | tuple[str, int] | None = None,
) -> None:
    """Copy one staged page into a persistent cache block.

    The caller must provide a free target block.  Victim replacement is not
    supported because this hook has no scratch buffer.

    ``remote_indices`` contains flattened token ids for attention and is not a
    source-block index.  The explicit ``page_slots`` table is therefore the
    only source of the staging slot used here.  A multi-page fetch must supply
    ``page_key`` so that an admission command cannot copy an unrelated page.

    Args:
        prepared: Worker-local staged fetch and its page/slot ownership table.
        target_cache: Persistent layer cache shaped ``[blocks, storage, 584]``.
        target_block_id: Destination persistent physical block id.
        layer_name: Layer targeted by the admission command.
        page_key: Optional ``(request_id, logical_page_id)`` selector.  It is
            required when ``prepared`` contains more than one page.

    Raises:
        ValueError: If the page selection or cache geometry is invalid.
        RuntimeError: If the prepared fetch was released.
    """
    if prepared.released:
        raise RuntimeError("Cannot copy a released Unified KV staging fetch.")
    if prepared.layer_name and prepared.layer_name != layer_name:
        raise ValueError(
            f"Staged fetch belongs to layer {prepared.layer_name!r}, not "
            f"{layer_name!r}."
        )
    if (
        isinstance(target_block_id, bool)
        or not isinstance(target_block_id, int)
        or target_block_id < 0
    ):
        raise ValueError("target_block_id must be a non-negative integer.")
    if target_cache.ndim != 3 or target_cache.shape[-1] != 584:
        raise ValueError(
            "Persistent Unified KV cache must have shape [blocks, storage, 584]."
        )
    if target_block_id >= target_cache.shape[0]:
        raise ValueError(
            f"target_block_id {target_block_id} exceeds cache blocks "
            f"{target_cache.shape[0]}."
        )

    slots = dict(prepared.page_slots)
    if page_key is None:
        if len(slots) != 1:
            raise ValueError(
                "page_key is required when a staging fetch contains multiple pages."
            )
        source_slot = next(iter(slots.values()))
    else:
        if isinstance(page_key, ResidencyKey):
            lookup_key = page_key
        else:
            lookup_key = ResidencyKey(
                namespace_id=prepared.namespace_id,
                request_id=page_key[0],
                logical_page_id=page_key[1],
            )
        try:
            source_slot = slots[lookup_key]
        except KeyError as exc:
            raise ValueError(
                f"Page {lookup_key!r} is not staged in this fetch."
            ) from exc

    if source_slot < 0 or source_slot >= prepared.staging_cache.shape[0]:
        raise ValueError(f"Invalid staging slot {source_slot}.")
    source_page = prepared.staging_cache[source_slot]
    if source_page.ndim != 2 or source_page.shape != target_cache.shape[1:]:
        raise ValueError(
            f"Staging payload shape {tuple(source_page.shape)} does not match "
            f"persistent page shape {tuple(target_cache.shape[1:])}."
        )

    source = prepared.staging_cache
    source_indices = torch.tensor([source_slot], dtype=torch.long, device=source.device)
    target_indices = torch.tensor(
        [target_block_id], dtype=torch.long, device=target_cache.device
    )
    copy_fn = getattr(current_platform, "insert_blocks_to_device", None)
    if copy_fn is None:
        target_cache[target_indices] = source[source_indices].to(
            device=target_cache.device
        )
    else:
        copy_fn(source, target_cache, source_indices, target_indices)


def _copy_staging_slot_to_persistent(
    staging_cache: torch.Tensor,
    source_slot: int,
    target_cache: torch.Tensor,
    target_block_id: int,
) -> None:
    """Copy one explicit arena slot without consulting token indices."""
    if target_cache.ndim != 3 or target_cache.shape[-1] != 584:
        raise ValueError(
            "Persistent Unified KV cache must have shape [blocks, storage, 584]."
        )
    if (
        isinstance(target_block_id, bool)
        or not isinstance(target_block_id, int)
        or target_block_id < 0
    ):
        raise ValueError("target_block_id must be a non-negative integer.")
    if target_block_id >= target_cache.shape[0]:
        raise ValueError(f"target_block_id {target_block_id} exceeds cache blocks")
    if source_slot < 0 or source_slot >= staging_cache.shape[0]:
        raise ValueError(f"Invalid staging slot {source_slot}.")
    source_page = staging_cache[source_slot]
    if source_page.ndim != 2 or source_page.shape != target_cache.shape[1:]:
        raise ValueError(
            f"Staging payload shape {tuple(source_page.shape)} does not match "
            f"persistent page shape {tuple(target_cache.shape[1:])}."
        )
    source_indices = torch.tensor(
        [source_slot], dtype=torch.long, device=staging_cache.device
    )
    target_indices = torch.tensor(
        [target_block_id], dtype=torch.long, device=target_cache.device
    )
    copy_fn = getattr(current_platform, "insert_blocks_to_device", None)
    if copy_fn is None:
        target_cache[target_indices] = staging_cache[source_indices].to(
            device=target_cache.device
        )
    else:
        copy_fn(staging_cache, target_cache, source_indices, target_indices)


class UnifiedKVStagingProvider:
    """Resolve one C4A layer's misses into a shared worker staging arena."""

    def __init__(
        self,
        *,
        arena: StagingArena,
        fetch_backend: UnifiedKVStagingFetchBackend,
        layer_name: str,
        namespace_id: int,
        geometry: StagingPageGeometry,
        token_to_request=None,
        residency_store: ResidencyStateStore | None = None,
        command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
        | None = None,
        command_batch_lookup: Callable[[Sequence[tuple]], Sequence[Any | None]]
        | None = None,
        result_sink: Callable[[Any], None] | None = None,
        candidate_sink: Callable[[Any], None] | None = None,
        candidate_batch_sink: Callable[[Sequence[Any]], None] | None = None,
        copy_sink: Callable[[int], None] | None = None,
        retained_sink: Callable[[int, int], None] | None = None,
        rejected_sink: Callable[[int], None] | None = None,
        duplicate_read_sink: Callable[[int], None] | None = None,
        retained_hit_sink: Callable[[int], None] | None = None,
        retained_release_sink: Callable[[int], None] | None = None,
        backend_duplicate_sink: Callable[[int], None] | None = None,
        replacement_executor: ReplacementWorkerExecutor | None = None,
    ) -> None:
        self._arena = arena
        self._fetch_backend = fetch_backend
        self._layer_name = layer_name
        self._namespace_id = namespace_id
        self._geometry = geometry
        self._token_to_request = token_to_request or (lambda idx: str(idx))
        self._residency_store = residency_store
        # Keep connector callbacks, rather than a per-step command snapshot. The
        # worker replaces its command table on every bind, while these callbacks
        # continue to resolve the current table at copy time.
        self._command_lookup = command_lookup
        self._command_batch_lookup = command_batch_lookup
        self._result_sink = result_sink
        self._candidate_sink = candidate_sink
        self._candidate_batch_sink = candidate_batch_sink
        self._copy_sink = copy_sink
        self._retained_sink = retained_sink
        self._rejected_sink = rejected_sink
        self._duplicate_read_sink = duplicate_read_sink
        self._retained_hit_sink = retained_hit_sink
        self._retained_release_sink = retained_release_sink
        self._backend_duplicate_sink = backend_duplicate_sink
        self._replacement_executor = replacement_executor
        self._replacement_transactions: dict[tuple, object] = {}
        self._replacement_caches: dict[tuple, torch.Tensor] = {}
        self._slot_id_buffers: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor
        ] = {}
        self._remote_index_buffers: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor
        ] = {}
        self._remote_lens_buffers: dict[
            tuple[torch.device, tuple[int, ...]], torch.Tensor
        ] = {}

    def lookup_admission_command(self, identity):
        """Resolve the command currently bound by the connector worker."""
        if self._command_lookup is None:
            return None
        return self._command_lookup(identity)

    def lookup_admission_commands(self, identities: Sequence[tuple]):
        """Resolve several commands without repeated connector dispatch."""
        if self._command_batch_lookup is not None:
            commands = tuple(self._command_batch_lookup(identities))
            if len(commands) != len(identities):
                raise ValueError(
                    "Unified KV admission batch lookup returned the wrong length."
                )
            return commands
        return tuple(self.lookup_admission_command(identity) for identity in identities)

    def record_admission_result(self, result) -> None:
        """Send a completed admission result to the connector worker."""
        if self._result_sink is None:
            raise RuntimeError("Unified KV admission result sink is not configured.")
        self._result_sink(result)

    def record_staged_candidate(self, candidate) -> None:
        """Send one retained page with its worker-local CAS version."""
        if self._candidate_sink is None:
            return
        from vllm.v1.unified_kv.admission import AdmissionResult

        key = getattr(candidate, "key", candidate)
        if not all(
            hasattr(key, name)
            for name in ("namespace_id", "request_id", "logical_page_id", "fetch_epoch")
        ):
            self._candidate_sink(candidate)
            return
        record = None
        if self._residency_store is not None:
            record = self._residency_store.snapshot(
                ResidencyKey(
                    key.namespace_id,
                    key.request_id,
                    key.logical_page_id,
                    key.request_generation,
                )
            )
        if record is None or record.state != PageResidencyState.STAGED:
            raise RuntimeError("Retained page is not in worker-local STAGED state.")
        self._candidate_sink(
            AdmissionResult(
                request_id=key.request_id,
                namespace_id=key.namespace_id,
                layer_name=self._layer_name,
                logical_page_id=key.logical_page_id,
                action="staging_only",
                copy_completed=False,
                target_block_id=None,
                victim_logical_page_id=None,
                fetch_epoch=key.fetch_epoch,
                staged_version=record.version,
                victim_version=None,
                staged_score=None,
                victim_score=None,
                worker_step=0,
                victim_fetch_epoch=None,
                request_generation=key.request_generation,
            )
        )

    emit_staged_candidate = record_staged_candidate

    def record_staged_candidates(
        self,
        prepared: PreparedStagingFetch,
        page_keys: Sequence[ResidencyKey],
    ) -> None:
        """Publish several retained pages after one retained-entry lookup."""
        if (
            self._candidate_sink is None and self._candidate_batch_sink is None
        ) or not page_keys:
            return
        entry_by_key = {
            (
                entry.key.namespace_id,
                entry.key.request_id,
                entry.key.logical_page_id,
                entry.key.fetch_epoch,
                entry.key.request_generation,
            ): entry
            for entry in self.retained_candidates(prepared.fetch_epoch)
        }
        residency_keys = tuple(
            ResidencyKey(
                key.namespace_id,
                key.request_id,
                key.logical_page_id,
                key.request_generation,
            )
            for key in page_keys
        )
        records = (
            self._residency_store.snapshot_many(residency_keys)
            if self._residency_store is not None
            else {}
        )
        candidates = []
        for key, residency_key in zip(page_keys, residency_keys, strict=True):
            fetch_epoch = prepared.page_fetch_epoch_map.get(key, prepared.fetch_epoch)
            entry = entry_by_key.get(
                (
                    residency_key.namespace_id,
                    residency_key.request_id,
                    residency_key.logical_page_id,
                    fetch_epoch,
                    residency_key.request_generation,
                )
            )
            if entry is None:
                raise RuntimeError(f"Retained page {key!r} is missing.")
            candidates.append(
                self._make_staged_candidate(entry, records.get(residency_key))
            )
        if self._candidate_batch_sink is not None:
            self._candidate_batch_sink(candidates)
        else:
            for candidate in candidates:
                self._candidate_sink(candidate)

    def _make_staged_candidate(self, entry, record=None):
        from vllm.v1.unified_kv.admission import AdmissionResult

        key = entry.key
        if self._residency_store is not None and record is None:
            record = self._residency_store.snapshot(
                ResidencyKey(
                    key.namespace_id,
                    key.request_id,
                    key.logical_page_id,
                    key.request_generation,
                )
            )
            if record is None or record.state != PageResidencyState.STAGED:
                raise RuntimeError("Retained page is not in worker-local STAGED state.")
            staged_version = record.version
        else:
            staged_version = 0
        return AdmissionResult(
            request_id=key.request_id,
            namespace_id=key.namespace_id,
            layer_name=self._layer_name,
            logical_page_id=key.logical_page_id,
            action="staging_only",
            copy_completed=False,
            target_block_id=None,
            victim_logical_page_id=None,
            fetch_epoch=key.fetch_epoch,
            staged_version=staged_version,
            victim_version=None,
            staged_score=None,
            victim_score=None,
            worker_step=0,
            victim_fetch_epoch=None,
            request_generation=key.request_generation,
        )

    def _record_staged_candidate_entry(self, entry, record=None) -> None:
        if self._candidate_sink is None:
            return
        self._candidate_sink(self._make_staged_candidate(entry, record))

    def set_admission_callbacks(
        self,
        *,
        command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
        | None = None,
        command_batch_lookup: Callable[[Sequence[tuple]], Sequence[Any | None]]
        | None = None,
        result_sink: Callable[[Any], None] | None = None,
        candidate_sink: Callable[[Any], None] | None = None,
        candidate_batch_sink: Callable[[Sequence[Any]], None] | None = None,
        copy_sink: Callable[[int], None] | None = None,
        retained_sink: Callable[[int, int], None] | None = None,
        rejected_sink: Callable[[int], None] | None = None,
        duplicate_read_sink: Callable[[int], None] | None = None,
        retained_hit_sink: Callable[[int], None] | None = None,
        retained_release_sink: Callable[[int], None] | None = None,
        backend_duplicate_sink: Callable[[int], None] | None = None,
    ) -> None:
        """Update callback targets without replacing the registered provider."""
        self._command_lookup = command_lookup
        self._command_batch_lookup = command_batch_lookup
        self._result_sink = result_sink
        self._candidate_sink = candidate_sink
        self._candidate_batch_sink = candidate_batch_sink
        self._copy_sink = copy_sink
        self._retained_sink = retained_sink
        self._rejected_sink = rejected_sink
        self._duplicate_read_sink = duplicate_read_sink
        self._retained_hit_sink = retained_hit_sink
        self._retained_release_sink = retained_release_sink
        self._backend_duplicate_sink = backend_duplicate_sink

    def set_staged_candidate_sink(self, candidate_sink) -> None:
        self._candidate_sink = candidate_sink

    def set_staged_candidate_batch_sink(self, candidate_batch_sink) -> None:
        self._candidate_batch_sink = candidate_batch_sink

    def _record_copy(self, count: int = 1) -> None:
        if self._copy_sink is None:
            return
        try:
            self._copy_sink(count, self._geometry.payload_bytes)
        except TypeError:
            self._copy_sink(count)

    def _record_retained(self, count: int = 1) -> None:
        if self._retained_sink is not None:
            self._retained_sink(
                count,
                self._arena.retained_pages_for(
                    self._namespace_id,
                    self._layer_name,
                ),
            )

    def _record_rejected(self, count: int = 1) -> None:
        if self._rejected_sink is not None:
            self._rejected_sink(count)

    def _record_duplicate_read(self, count: int) -> None:
        if count and self._duplicate_read_sink is not None:
            self._duplicate_read_sink(count)

    def _record_backend_duplicate_reads(self, count: int) -> None:
        if count and self._backend_duplicate_sink is not None:
            self._backend_duplicate_sink(count)

    def _record_retained_hit(self, count: int = 1) -> None:
        if self._retained_hit_sink is not None:
            self._retained_hit_sink(count)

    def _record_retained_release(self, count: int = 1) -> None:
        if self._retained_release_sink is not None:
            self._retained_release_sink(count)

    @property
    def arena(self) -> StagingArena:
        return self._arena

    @property
    def namespace_id(self) -> int:
        return self._namespace_id

    @property
    def residency_store(self) -> ResidencyStateStore | None:
        return self._residency_store

    def retain(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> tuple[tuple[ResidencyKey, int], ...]:
        """Retain staged pages for later admission after transient cleanup."""
        page_keys = None if page_key is None else (page_key,)
        return self.retain_pages(prepared, page_keys=page_keys)

    def retain_pages(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_keys: Sequence[ResidencyKey | tuple[str, int]] | None = None,
    ) -> tuple[tuple[ResidencyKey, int], ...]:
        """Retain multiple staged pages with one metadata pass.

        The page-selection and retained-key bookkeeping used to run once per
        page.  Batched admission makes those operations linear in the fetch
        size instead of quadratic when a decode step retains many pages.
        """
        if prepared.released:
            raise RuntimeError("Cannot retain a released Unified KV staging fetch.")
        if not prepared.staged:
            raise RuntimeError("A staging fetch must complete before retention.")

        if page_keys is None:
            selected = prepared.page_slots
        else:
            slot_by_key = dict(prepared.page_slots)
            normalized_keys = tuple(
                self._normalize_page_key(prepared, key) for key in page_keys
            )
            selected_list: list[tuple[ResidencyKey, int]] = []
            for key in normalized_keys:
                slot = slot_by_key.get(key)
                if slot is None:
                    raise ValueError(f"Page {key!r} is not staged in this fetch.")
                selected_list.append((key, slot))
            selected = tuple(selected_list)

        retained: list[tuple[ResidencyKey, int]] = []
        already_retained = set(prepared.retained_page_keys)
        fetch_epochs = prepared.page_fetch_epoch_map
        for key, _ in selected:
            try:
                slot = self._arena.retain(
                    self._namespace_id,
                    self._layer_name,
                    key.request_id,
                    key.logical_page_id,
                    fetch_epochs.get(key, prepared.fetch_epoch),
                    key.request_generation,
                )
            except RetainedCapacityError:
                continue
            if slot == NO_STAGING_SLOT:
                raise RuntimeError(f"Page {key!r} is no longer retained by its event.")
            retained.append((key, slot))
        retained_keys = set(prepared.retained_page_keys)
        retained_keys.update(key for key, _ in retained)
        prepared.retained_page_keys = tuple(
            key for key, _ in prepared.page_slots if key in retained_keys
        )
        newly_retained = sum(key not in already_retained for key, _ in retained)
        if newly_retained:
            self._record_retained(newly_retained)
        return tuple(retained)

    retain_staged_fetch = retain

    def lookup_retained(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> int:
        """Look up a retained slot for this provider's layer."""
        slot = self._arena.lookup_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if slot != NO_STAGING_SLOT:
            self._record_retained_hit()
        return slot

    lookup_retained_page = lookup_retained

    @staticmethod
    def fetch_epoch_for_page(
        prepared: PreparedStagingFetch, page_key: ResidencyKey
    ) -> int:
        """Return the epoch that owns a page in this event."""
        fetch_epoch = prepared.page_fetch_epoch_map.get(page_key)
        if fetch_epoch is not None:
            return fetch_epoch
        for key, fetch_epoch in prepared.page_fetch_epochs:
            if key == page_key:
                return fetch_epoch
        return prepared.fetch_epoch

    def retained_candidates(
        self, fetch_epoch: int | None = None
    ) -> tuple[RetainedStagingEntry, ...]:
        """Return retained page metadata for later command consumption."""
        entries = self._arena.retained_entries(self._namespace_id, self._layer_name)
        if fetch_epoch is None:
            return entries
        return tuple(entry for entry in entries if entry.key.fetch_epoch == fetch_epoch)

    def evict_retained(self, entry: RetainedStagingEntry) -> None:
        """Finalize metadata for an entry evicted by the shared arena policy."""
        key = entry.key
        if key.layer_name != self._layer_name:
            raise ValueError(
                f"Retained entry belongs to layer {key.layer_name!r}, not "
                f"{self._layer_name!r}."
            )
        if self._residency_store is not None:
            residency_key = ResidencyKey(
                self._namespace_id,
                key.request_id,
                key.logical_page_id,
                key.request_generation,
            )
            record = self._residency_store.snapshot(residency_key)
            if record is not None and record.state == PageResidencyState.STAGED:
                self._residency_store.transition(
                    residency_key,
                    PageResidencyState.STAGED,
                    PageResidencyState.REMOTE,
                    expected_epoch=key.fetch_epoch,
                    reason="retained_eviction",
                )
        self._record_retained(0)
        self._record_retained_release()

    def release_retained(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> int:
        """Release retained pages idempotently and return the count removed."""
        if page_key is None:
            keys = prepared.retained_page_keys
        else:
            keys = (self._normalize_page_key(prepared, page_key),)
        released = 0
        for key in keys:
            if self.release_retained_page(
                key.request_id,
                key.logical_page_id,
                self.fetch_epoch_for_page(prepared, key),
                key.request_generation,
            ):
                released += 1
        prepared.retained_page_keys = tuple(
            key for key in prepared.retained_page_keys if key not in keys
        )
        return released

    def release_retained_page(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> bool:
        """Release one retained page; repeated calls are harmless."""
        retained_slot = self._arena.lookup_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if retained_slot == NO_STAGING_SLOT:
            return False
        if self._residency_store is not None:
            key = ResidencyKey(
                self._namespace_id,
                request_id,
                logical_page_id,
                request_generation,
            )
            record = self._residency_store.snapshot(key)
            if record is not None and record.state == PageResidencyState.STAGED:
                self._residency_store.transition(
                    key,
                    PageResidencyState.STAGED,
                    PageResidencyState.REMOTE,
                    expected_epoch=fetch_epoch,
                    reason="retained_release",
                )
        released = self._arena.release_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if released:
            self._record_retained(0)
            self._record_retained_release()
        return released

    def _normalize_page_key(
        self,
        prepared: PreparedStagingFetch,
        page_key: ResidencyKey | tuple[str, int],
    ) -> ResidencyKey:
        if isinstance(page_key, ResidencyKey):
            key = page_key
        else:
            key = ResidencyKey(
                namespace_id=self._namespace_id,
                request_id=page_key[0],
                logical_page_id=page_key[1],
            )
        if key.namespace_id != self._namespace_id:
            raise ValueError(f"Page {key!r} belongs to another namespace.")
        return key

    def submit(
        self,
        *,
        req_ids: torch.Tensor,
        is_valid: torch.Tensor,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        storage_block_size: int,
        request_ids: tuple[str | None, ...] | None = None,
        request_generations: tuple[int, ...] | None = None,
        token_request_ids: tuple[str | None, ...] | None = None,
        token_request_generations: tuple[int, ...] | None = None,
    ) -> PreparedStagingFetch:
        if storage_block_size != self._geometry.storage_block_size:
            raise ValueError(
                f"storage_block_size {storage_block_size} != configured "
                f"{self._geometry.storage_block_size}."
            )
        n_tokens, topk = topk_indices.shape
        if is_remote.shape != (n_tokens, topk):
            raise ValueError(
                f"is_remote shape {tuple(is_remote.shape)} != {(n_tokens, topk)}"
            )
        if is_valid.shape != (n_tokens,):
            raise ValueError(f"is_valid shape {tuple(is_valid.shape)} != {(n_tokens,)}")
        if req_ids.shape != (n_tokens,):
            raise ValueError(f"req_ids shape {tuple(req_ids.shape)} != {(n_tokens,)}")

        if token_request_ids is not None:
            if len(token_request_ids) != n_tokens:
                raise ValueError("token_request_ids must align with req_ids.")
            token_to_request = list(token_request_ids)
            if token_request_generations is None:
                token_to_generation = [0] * n_tokens
            else:
                if len(token_request_generations) != n_tokens:
                    raise ValueError(
                        "token_request_generations must align with req_ids."
                    )
                token_to_generation = list(token_request_generations)
        else:
            req_ids_cpu = req_ids.detach().cpu().tolist()
            if request_ids is not None:
                token_to_request = [
                    self._request_id(request_ids, i) for i in req_ids_cpu
                ]
                if request_generations is None:
                    request_generations = (0,) * len(request_ids)
                if len(request_generations) != len(request_ids):
                    raise ValueError("request_generations must align with request_ids.")
                token_to_generation = [request_generations[i] for i in req_ids_cpu]
            else:
                token_to_request = [self._token_to_request(i) for i in req_ids_cpu]
                token_to_generation = [0] * len(req_ids_cpu)

        request_ordinals: dict[str | None, int] = {}
        token_request_ordinal_values: list[int] = []
        for request_id in token_to_request:
            ordinal = request_ordinals.setdefault(request_id, len(request_ordinals))
            token_request_ordinal_values.append(ordinal)
        token_request_ordinals = torch.tensor(
            token_request_ordinal_values, dtype=torch.int64
        )

        remote_valid = is_remote & is_valid.unsqueeze(1) & (topk_indices >= 0)
        remote_rows, remote_cols = torch.where(remote_valid)
        selected_indices = topk_indices[remote_rows, remote_cols]
        if remote_rows.numel():
            # Pack both metadata columns before the single D2H synchronization.
            selected_token_pages = torch.stack(
                (
                    remote_rows.to(dtype=torch.int64),
                    torch.div(
                        selected_indices,
                        storage_block_size,
                        rounding_mode="floor",
                    ).to(dtype=torch.int64),
                ),
                dim=1,
            ).cpu()
            unique_request_pages, selected_to_unique = _unified_kv_staging_plan(
                selected_token_pages, token_request_ordinals
            )
            unique_page_rows = unique_request_pages.tolist()
            pages = [
                (token_to_request[int(request_ordinal)], int(page_id))
                for request_ordinal, page_id in unique_page_rows
            ]
            duplicate_count = selected_token_pages.shape[0] - len(pages)
        else:
            selected_token_pages = torch.empty((0, 2), dtype=torch.int64, device="cpu")
            selected_to_unique = torch.empty((0,), dtype=torch.int64)
            pages = []
            duplicate_count = 0
        self._record_duplicate_read(duplicate_count)
        generation_by_request = dict(zip(token_to_request, token_to_generation))

        fetch_epoch = self._arena.begin_event(self._namespace_id)
        ticket: StagingFetchTicket | None = None
        transitioned = False
        slot_map: dict[tuple[str, int], int] = {}
        page_keys: tuple[ResidencyKey, ...] = ()
        fetched_page_keys: tuple[ResidencyKey, ...] = ()
        page_fetch_epochs: dict[ResidencyKey, int] = {}
        reused_retained_page_keys: list[ResidencyKey] = []
        try:
            reused_by_page = self._arena.reuse_retained_pages(
                self._namespace_id,
                self._layer_name,
                (
                    (request_id, page_id, generation_by_request[request_id])
                    for request_id, page_id in pages
                ),
            )
            page_key_list: list[ResidencyKey] = []
            fetched_page_key_list: list[ResidencyKey] = []
            fetch_pages: list[tuple[str, int]] = []
            for request_id, logical_page_id in pages:
                request_generation = generation_by_request[request_id]
                key = ResidencyKey(
                    namespace_id=self._namespace_id,
                    request_id=request_id,
                    logical_page_id=logical_page_id,
                    request_generation=request_generation,
                )
                page_key_list.append(key)
                retained = reused_by_page.get(
                    (request_id, logical_page_id, request_generation)
                )
                if retained is None:
                    fetch_pages.append((request_id, logical_page_id))
                    fetched_page_key_list.append(key)
                    continue

                slot_map[(request_id, logical_page_id)] = retained.staging_block_id
                page_fetch_epochs[key] = retained.key.fetch_epoch
                reused_retained_page_keys.append(key)

            slot_map.update(self._arena.claim(self._namespace_id, fetch_pages))
            page_keys = tuple(page_key_list)
            fetched_page_keys = tuple(fetched_page_key_list)
            page_fetch_epochs.update((key, fetch_epoch) for key in fetched_page_keys)
            if self._residency_store is not None and fetched_page_keys:
                self._residency_store.ensure_remote_many(fetched_page_keys)
                self._residency_store.transition_many(
                    [
                        {
                            "key": key,
                            "expected_state": PageResidencyState.REMOTE,
                            "target_state": PageResidencyState.FETCHING,
                            "staging_slot": slot_map[
                                (key.request_id, key.logical_page_id)
                            ],
                            "fetch_epoch": fetch_epoch,
                            "reason": "staging_submit",
                        }
                        for key in fetched_page_keys
                    ]
                )
                transitioned = True
            requests = [
                StagingPageRequest(
                    request_id=request_id,
                    layer_name=self._layer_name,
                    namespace_id=self._namespace_id,
                    logical_page_id=page_id,
                    staging_slot=slot_map[(request_id, page_id)],
                    fetch_epoch=fetch_epoch,
                    request_generation=generation_by_request[request_id],
                )
                for request_id, page_id in fetch_pages
            ]
            backend_keys = [
                (
                    request.request_id,
                    request.namespace_id,
                    request.layer_name,
                    request.logical_page_id,
                    request.fetch_epoch,
                    request.request_generation,
                )
                for request in requests
            ]
            self._record_backend_duplicate_reads(
                len(backend_keys) - len(set(backend_keys))
            )
            ticket = (
                self._fetch_backend.submit_batch(requests)
                if requests
                else _CompletedStagingFetchTicket()
            )

            buffer_key = (
                topk_indices.device,
                topk_indices.dtype,
                tuple(topk_indices.shape),
            )
            slot_ids = self._slot_id_buffers.get(buffer_key)
            if slot_ids is None:
                slot_ids = torch.empty_like(topk_indices)
                self._slot_id_buffers[buffer_key] = slot_ids
            slot_ids.fill_(UNSELECTED_SLOT)
            if selected_token_pages.shape[0]:
                unique_slot_bases_cpu = torch.empty(
                    (len(pages),), dtype=topk_indices.dtype
                )
                for page_index, (request_id, page_id) in enumerate(pages):
                    key = (request_id, page_id)
                    slot = slot_map.get(key)
                    if slot is None:
                        raise RuntimeError(
                            f"Unified KV page {key!r} was selected but not claimed."
                        )
                    unique_slot_bases_cpu[page_index] = slot * storage_block_size

                slot_bases = unique_slot_bases_cpu.index_select(
                    0, selected_to_unique
                ).to(device=topk_indices.device)
                offsets = selected_indices.remainder(storage_block_size).to(
                    dtype=topk_indices.dtype
                )
                slot_ids[remote_rows, remote_cols] = slot_bases + offsets
            compacted_slot_ids, compacted_remote_lens = compact_selected_slots(slot_ids)
            remote_indices = self._remote_index_buffers.get(buffer_key)
            if remote_indices is None:
                remote_indices = torch.empty_like(compacted_slot_ids)
                self._remote_index_buffers[buffer_key] = remote_indices
            remote_indices.copy_(compacted_slot_ids)
            lens_key = (
                topk_indices.device,
                tuple(compacted_remote_lens.shape),
            )
            remote_lens = self._remote_lens_buffers.get(lens_key)
            if remote_lens is None:
                remote_lens = torch.empty_like(compacted_remote_lens)
                self._remote_lens_buffers[lens_key] = remote_lens
            remote_lens.copy_(compacted_remote_lens)
            arena_buffer = self._arena.buffer
            assert arena_buffer is not None
            payload_elements = storage_block_size * 584
            if payload_elements != self._geometry.payload_bytes:
                raise RuntimeError(
                    f"Unified KV FlashMLA payload {payload_elements} != configured "
                    f"{self._geometry.payload_bytes}."
                )
            staging_cache = arena_buffer[:, :payload_elements].view(
                arena_buffer.shape[0], storage_block_size, 584
            )
            assert ticket is not None
            return PreparedStagingFetch(
                staging_cache=staging_cache,
                remote_indices=remote_indices.unsqueeze(1),
                remote_lens=remote_lens,
                ticket=ticket,
                namespace_id=self._namespace_id,
                fetch_epoch=fetch_epoch,
                page_keys=page_keys,
                page_slots=tuple(
                    (key, slot_map[(key.request_id, key.logical_page_id)])
                    for key in page_keys
                ),
                page_fetch_epochs=tuple(page_fetch_epochs.items()),
                page_fetch_epoch_map=page_fetch_epochs,
                fetched_page_keys=fetched_page_keys,
                layer_name=self._layer_name,
                retained_page_keys=tuple(reused_retained_page_keys),
                reused_retained_page_keys=tuple(reused_retained_page_keys),
            )
        except Exception:
            try:
                if transitioned and self._residency_store is not None:
                    self._transition_to_remote(
                        fetched_page_keys,
                        fetch_epoch,
                        expected=PageResidencyState.FETCHING,
                    )
            finally:
                try:
                    if ticket is not None:
                        ticket.close()
                finally:
                    self._arena.release_event(self._namespace_id, fetch_epoch)
            raise

    def copy_staged_page_to_persistent(
        self,
        prepared: PreparedStagingFetch,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> None:
        """Copy a selected staged page into this provider's layer cache."""
        try:
            copy_staged_page_to_persistent(
                prepared,
                target_cache,
                target_block_id,
                self._layer_name,
                page_key=page_key,
            )
            self._record_copy()
        except Exception:
            self._record_rejected()
            try:
                self.abort(prepared)
            finally:
                raise

    def copy_retained_page_to_persistent(
        self,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> None:
        """Copy a retained page selected by a later admission command."""
        source_slot = self.lookup_retained(
            request_id, logical_page_id, fetch_epoch, request_generation
        )
        if source_slot == NO_STAGING_SLOT:
            self._record_rejected()
            raise RuntimeError("Retained Unified KV staging page is unavailable.")
        arena_buffer = self._arena.buffer
        if arena_buffer is None:
            self._record_rejected()
            raise RuntimeError("Unified KV staging arena has no backing buffer.")
        payload_elements = self._geometry.payload_bytes
        staging_cache = arena_buffer[:, :payload_elements].view(
            arena_buffer.shape[0], self._geometry.storage_block_size, 584
        )
        try:
            _copy_staging_slot_to_persistent(
                staging_cache, source_slot, target_cache, target_block_id
            )
        except Exception:
            self._record_rejected()
            raise
        self._record_copy()

    def copy_replacement_page_to_persistent(
        self,
        prepared: PreparedStagingFetch,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        page_key: ResidencyKey,
        command,
    ) -> None:
        """Backup a victim and copy a staged page into its block."""
        if self._replacement_executor is None:
            raise RuntimeError("Unified KV victim replacement is not enabled.")
        if command.victim_logical_page_id is None:
            raise ValueError("replacement command has no victim page")
        transaction = ReplacementTransaction(
            ReplacementTransactionKey.from_command(command)
        )
        source_slot = dict(prepared.page_slots).get(page_key)
        if source_slot is None:
            raise ValueError(f"Page {page_key!r} is not staged in this fetch.")
        self._replacement_executor.prepare(transaction, target_cache)
        try:
            self._replacement_executor.copy_staged_page(
                transaction,
                prepared.staging_cache,
                source_slot,
                target_cache,
            )
        except Exception:
            self._replacement_executor.abort(transaction, target_cache)
            self._record_rejected()
            raise
        self._replacement_transactions[transaction.key] = transaction
        self._replacement_caches[transaction.key] = target_cache
        self._record_copy()
        return transaction

    def finalize_replacement_command(self, command) -> None:
        """Finalize or roll back a worker-side replacement transaction."""
        if self._replacement_executor is None:
            raise RuntimeError("Unified KV victim replacement is not enabled.")
        key = ReplacementTransactionKey.from_command(command)
        transaction = self._replacement_transactions.get(key)
        if transaction is None:
            raise RuntimeError("replacement transaction is not resident on worker")
        if command.replacement_phase == "commit":
            self._replacement_executor.commit(transaction)
        elif command.replacement_phase == "rollback":
            cache = self._replacement_caches.get(key)
            if cache is None:
                raise RuntimeError("replacement transaction has no persistent cache")
            self._replacement_executor.abort(transaction, cache)
        else:
            return
        self._replacement_transactions.pop(key, None)
        self._replacement_caches.pop(key, None)

    def finalize_replacement_transactions(self, persistent_cache: torch.Tensor) -> None:
        """Apply bound commit/rollback commands to resident worker transactions."""
        if self._replacement_executor is None:
            return
        for key, transaction in tuple(self._replacement_transactions.items()):
            identity = (
                key.staged_key.request_id,
                key.staged_key.namespace_id,
                key.staged_key.request_generation,
                self._layer_name,
                key.staged_key.logical_page_id,
                key.staged_fetch_epoch,
            )
            command = self.lookup_admission_command(identity)
            if command is None or command.replacement_phase == "prepare":
                continue
            if command.replacement_phase == "commit":
                self._replacement_executor.commit(transaction)
            elif command.replacement_phase == "rollback":
                self._replacement_executor.abort(transaction, persistent_cache)
            self._replacement_transactions.pop(key, None)
            self._replacement_caches.pop(key, None)

    def wait(self, prepared: PreparedStagingFetch) -> None:
        if prepared.released or prepared.staged:
            return
        try:
            prepared.ticket.wait()
        except Exception:
            self.abort(prepared)
            raise
        if self._arena.is_stale(prepared.namespace_id, prepared.fetch_epoch):
            self.abort(prepared)
            raise RuntimeError(
                f"Unified KV staging completion for layer {self._layer_name!r} "
                f"has stale epoch {prepared.fetch_epoch}."
            )
        if self._residency_store is not None and prepared.fetched_page_keys:
            try:
                self._residency_store.transition_many(
                    [
                        {
                            "key": key,
                            "expected_state": PageResidencyState.FETCHING,
                            "target_state": PageResidencyState.STAGED,
                            "expected_epoch": prepared.fetch_epoch,
                            "reason": "staging_complete",
                        }
                        for key in prepared.fetched_page_keys
                    ]
                )
            except Exception:
                self.abort(prepared)
                raise
        prepared.staged = True

    def release_after_current_stream(self, prepared: PreparedStagingFetch) -> None:
        if prepared.released:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        self._arena.release_after_event(
            prepared.namespace_id, event, prepared.fetch_epoch
        )
        try:
            if self._residency_store is not None and prepared.fetched_page_keys:
                retained = set(prepared.retained_page_keys)
                transient = tuple(
                    key for key in prepared.fetched_page_keys if key not in retained
                )
                self._transition_to_remote(
                    transient,
                    prepared.fetch_epoch,
                    expected=PageResidencyState.STAGED,
                )
        finally:
            prepared.released = True

    def abort(self, prepared: PreparedStagingFetch) -> None:
        if prepared.released:
            return
        try:
            prepared.ticket.close()
        finally:
            try:
                reused = set(prepared.reused_retained_page_keys)
                for key in prepared.retained_page_keys:
                    if key in reused:
                        continue
                    self._arena.release_retained(
                        self._namespace_id,
                        self._layer_name,
                        key.request_id,
                        key.logical_page_id,
                        self.fetch_epoch_for_page(prepared, key),
                        key.request_generation,
                    )
                prepared.retained_page_keys = ()
                if self._residency_store is not None and prepared.fetched_page_keys:
                    self._transition_to_remote(
                        prepared.fetched_page_keys,
                        prepared.fetch_epoch,
                        expected=(
                            PageResidencyState.STAGED
                            if prepared.staged
                            else PageResidencyState.FETCHING
                        ),
                    )
            finally:
                self._arena.release_event(prepared.namespace_id, prepared.fetch_epoch)
                prepared.released = True

    def _transition_to_remote(
        self,
        page_keys: tuple[ResidencyKey, ...],
        fetch_epoch: int,
        *,
        expected: PageResidencyState,
    ) -> None:
        if self._residency_store is None or not page_keys:
            return
        self._residency_store.transition_many(
            [
                {
                    "key": key,
                    "expected_state": expected,
                    "target_state": PageResidencyState.REMOTE,
                    "expected_epoch": fetch_epoch,
                    "reason": "staging_release",
                }
                for key in page_keys
            ]
        )

    def __call__(self, **kwargs):
        """Synchronous compatibility wrapper used by focused provider tests."""
        prepared = self.submit(**kwargs)
        self.wait(prepared)
        return (
            prepared.staging_cache,
            prepared.remote_indices,
            prepared.remote_lens,
        )

    @staticmethod
    def _request_id(request_ids: tuple[str | None, ...], req_idx: int) -> str:
        if req_idx < 0 or req_idx >= len(request_ids):
            raise IndexError(
                f"request index {req_idx} out of range for "
                f"{len(request_ids)} request ids"
            )
        request_id = request_ids[req_idx]
        if request_id is None:
            raise RuntimeError(f"Request index {req_idx} has no Unified KV request id.")
        return request_id
