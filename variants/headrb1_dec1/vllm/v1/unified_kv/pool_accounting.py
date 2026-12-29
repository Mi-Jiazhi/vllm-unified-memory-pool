# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Logical ownership accounting for conserved Unified KV pools.

The accounting model deliberately tracks logical pages rather than CUDA
allocations.  Staging and writeback scratch are transport resources and are
reported separately from the unique prompt-page owner.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock


class PoolOwnership(str, Enum):
    """Abstract owner of a conserved prompt page."""

    P_OWNED = "p_owned"
    D_OWNED = "d_owned"


class PendingSwapPhase(str, Enum):
    """Protocol phases after D has admitted a replacement."""

    PREPARED = "prepared"
    P_COMMITTED = "p_committed"


@dataclass(frozen=True, slots=True)
class LogicalPageKey:
    """Identity of a prompt page in the conserved layer set."""

    request_id: str
    layer_index: int
    logical_page_id: int

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.layer_index < 0 or self.logical_page_id < 0:
            raise ValueError("layer_index and logical_page_id must be non-negative")


@dataclass(frozen=True, slots=True)
class PendingSwap:
    """A validated replacement awaiting one or both sides of publication."""

    request_id: str
    layer_index: int
    incoming_page_id: int
    victim_page_id: int
    p_block_id: int
    d_block_id: int
    scratch_slot: int
    required_fetch_seq: int
    writeback_seq: int
    phase: PendingSwapPhase = PendingSwapPhase.PREPARED

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        if self.incoming_page_id < 0 or self.victim_page_id < 0:
            raise ValueError("logical page ids must be non-negative")
        if self.incoming_page_id == self.victim_page_id:
            raise ValueError("incoming and victim pages must differ")
        for name in (
            "p_block_id",
            "d_block_id",
            "scratch_slot",
            "required_fetch_seq",
            "writeback_seq",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def key(self) -> tuple[str, int, int, int]:
        return (
            self.request_id,
            self.layer_index,
            self.incoming_page_id,
            self.victim_page_id,
        )


@dataclass(frozen=True, slots=True)
class PoolAccountingSnapshot:
    """Immutable metrics snapshot for one accounting instance."""

    p_owned_prompt_pages: int
    d_owned_prompt_pages: int
    prompt_pages: int
    prepared_pending_swaps: int
    p_committed_pending_swaps: int
    staging_pages_in_use: int
    scratch_pages_in_use: int
    transient_admission_fallbacks: int
    bounded_wait_count: int
    bounded_wait_time_ns: int
    duplicate_warm_pages: int
    high_water_row_metadata_bytes: int
    row_metadata_bytes: int

    @property
    def transport_pages_in_use(self) -> int:
        return self.staging_pages_in_use + self.scratch_pages_in_use


UKV_ROW_OWNED_BY_DECODE = -2


@dataclass(frozen=True, slots=True)
class RowSwapResult:
    """Result of one producer-side logical row swap."""

    request_id: str
    request_generation: int
    layer_index: int
    incoming_page_id: int
    victim_page_id: int
    p_block_id: int


class ConservedRowTable:
    """Layer-qualified producer rows with atomic two-page publication.

    This is a host-side reference model for the producer CTA protocol. The
    payload callback is invoked before either logical row changes, while the
    per-request/layer lock prevents overlapping swaps from publishing a torn
    pair. The CUDA implementation can use the same expected-old validation and
    epoch protocol without sharing this Python state.
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, int, int], list[int]] = {}
        self._generations: dict[str, int] = {}
        self._epochs: dict[tuple[str, int], int] = {}
        self._locks: dict[tuple[str, int], RLock] = {}
        self._payloads: dict[tuple[str, int, int], bytes] = {}
        self._lock = RLock()

    def install_request(
        self,
        request_id: str,
        *,
        request_generation: int,
        rows_by_layer: dict[int, list[int] | tuple[int, ...]],
        payloads_by_layer_block: dict[tuple[int, int], bytes] | None = None,
    ) -> None:
        """Install all layer rows before the request becomes fetchable."""
        if not request_id:
            raise ValueError("request_id must be non-empty")
        if request_generation < 0:
            raise ValueError("request_generation must be non-negative")
        with self._lock:
            if any(key[0] == request_id for key in self._rows):
                raise ValueError(f"request {request_id!r} is already installed")
            self._generations[request_id] = request_generation
            for layer_index, row in rows_by_layer.items():
                if layer_index < 0 or not row:
                    raise ValueError("layer rows must be non-empty")
                values = [int(block_id) for block_id in row]
                if any(block_id < -1 for block_id in values):
                    raise ValueError("initial rows may only contain block ids or -1")
                key = (request_id, request_generation, layer_index)
                self._rows[key] = values
                self._epochs[(request_id, layer_index)] = 0
                self._locks[(request_id, layer_index)] = RLock()
                if payloads_by_layer_block is not None:
                    for block_id in set(values):
                        payload = payloads_by_layer_block.get((layer_index, block_id))
                        if payload is not None:
                            self._payloads[(request_id, layer_index, block_id)] = (
                                payload
                            )

    def read_row(
        self,
        request_id: str,
        *,
        request_generation: int,
        layer_index: int,
        logical_page_id: int,
    ) -> int:
        """Read a row only when its epoch is stable and even."""
        key = self._row_key(
            request_id, request_generation, layer_index, logical_page_id
        )
        lock = self._locks[(request_id, layer_index)]
        with lock:
            epoch_before = self._epochs[(request_id, layer_index)]
            if epoch_before % 2:
                raise RuntimeError("row epoch is unstable")
            value = self._rows[key][logical_page_id]
            epoch_after = self._epochs[(request_id, layer_index)]
            if epoch_before != epoch_after or epoch_after % 2:
                raise RuntimeError("row epoch changed during read")
            return value

    def mark_decode_owned(
        self,
        request_id: str,
        *,
        request_generation: int,
        layer_index: int,
        logical_page_ids: Sequence[int],
    ) -> None:
        """Publish warm ownership without changing the physical payload."""
        row, lock = self._get_row(request_id, request_generation, layer_index)
        pages = tuple(int(page_id) for page_id in logical_page_ids)
        with lock:
            self._validate_pages(row, pages)
            for page_id in pages:
                if row[page_id] < 0:
                    raise RuntimeError("warm page is not producer-owned")
            self._epochs[(request_id, layer_index)] += 1
            for page_id in pages:
                row[page_id] = UKV_ROW_OWNED_BY_DECODE
            self._epochs[(request_id, layer_index)] += 1

    def publish_swap(
        self,
        request_id: str,
        *,
        request_generation: int,
        layer_index: int,
        incoming_page_id: int,
        victim_page_id: int,
        expected_incoming_block: int,
        expected_victim_block: int = UKV_ROW_OWNED_BY_DECODE,
        victim_payload: bytes,
        payload_writer: Callable[[str, int, int, bytes], None],
    ) -> RowSwapResult:
        """Copy victim bytes, then atomically publish the two-row transition."""
        row, lock = self._get_row(request_id, request_generation, layer_index)
        with lock:
            self._validate_pages(row, (incoming_page_id, victim_page_id))
            if incoming_page_id == victim_page_id:
                raise ValueError("incoming and victim pages must differ")
            if row[incoming_page_id] != expected_incoming_block:
                raise RuntimeError("incoming row expected-old validation failed")
            if row[victim_page_id] != expected_victim_block:
                raise RuntimeError("victim row expected-old validation failed")
            p_block_id = row[incoming_page_id]
            payload_writer(
                request_id,
                layer_index,
                p_block_id,
                victim_payload,
            )
            self._payloads[(request_id, layer_index, p_block_id)] = victim_payload
            self._epochs[(request_id, layer_index)] += 1
            row[victim_page_id] = p_block_id
            row[incoming_page_id] = UKV_ROW_OWNED_BY_DECODE
            self._epochs[(request_id, layer_index)] += 1
            return RowSwapResult(
                request_id=request_id,
                request_generation=request_generation,
                layer_index=layer_index,
                incoming_page_id=incoming_page_id,
                victim_page_id=victim_page_id,
                p_block_id=p_block_id,
            )

    def payload(
        self,
        request_id: str,
        *,
        request_generation: int,
        layer_index: int,
        block_id: int,
    ) -> bytes | None:
        """Return the latest payload written to a producer block."""
        self._require_generation(request_id, request_generation)
        return self._payloads.get((request_id, layer_index, block_id))

    def epoch(self, request_id: str, *, layer_index: int) -> int:
        """Return the current even row epoch."""
        return self._epochs[(request_id, layer_index)]

    def _row_key(
        self,
        request_id: str,
        request_generation: int,
        layer_index: int,
        logical_page_id: int,
    ) -> tuple[str, int, int]:
        row, _ = self._get_row(request_id, request_generation, layer_index)
        self._validate_pages(row, (logical_page_id,))
        return request_id, request_generation, layer_index

    def _get_row(
        self,
        request_id: str,
        request_generation: int,
        layer_index: int,
    ) -> tuple[list[int], RLock]:
        self._require_generation(request_id, request_generation)
        key = (request_id, request_generation, layer_index)
        try:
            return self._rows[key], self._locks[(request_id, layer_index)]
        except KeyError as exc:
            raise KeyError(f"unknown conserved row {key!r}") from exc

    def _require_generation(self, request_id: str, request_generation: int) -> None:
        if self._generations.get(request_id) != request_generation:
            raise RuntimeError("request generation mismatch")

    @staticmethod
    def _validate_pages(row: list[int], pages: Sequence[int]) -> None:
        if any(page_id < 0 or page_id >= len(row) for page_id in pages):
            raise IndexError("logical page is outside the row")


class UnifiedKVPoolAccounting:
    """Thread-safe logical ownership ledger.

    The class is intentionally independent of schedulers, CUDA tensors, and
    block-pool objects.  Runtime integrations can therefore use it at
    request/layer boundaries and tests can exercise ownership ordering without
    a GPU.
    """

    def __init__(
        self,
        *,
        staging_capacity: int = 0,
        scratch_capacity: int = 0,
        row_metadata_max_bytes: int = 0,
    ) -> None:
        for name, value in (
            ("staging_capacity", staging_capacity),
            ("scratch_capacity", scratch_capacity),
            ("row_metadata_max_bytes", row_metadata_max_bytes),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        self.staging_capacity = staging_capacity
        self.scratch_capacity = scratch_capacity
        self.row_metadata_max_bytes = row_metadata_max_bytes
        self._owners: dict[LogicalPageKey, PoolOwnership] = {}
        self._prompt_pages: dict[tuple[str, int], int] = {}
        self._pending: dict[tuple[str, int, int, int], PendingSwap] = {}
        self._warm_released: set[tuple[str, int, int]] = set()
        self._staging_pages = 0
        self._scratch_pages = 0
        self._transient_fallbacks = 0
        self._bounded_wait_count = 0
        self._bounded_wait_time_ns = 0
        self._duplicate_warm_pages = 0
        self._row_metadata_bytes = 0
        self._row_metadata_high_water = 0
        self._lock = RLock()

    def install_request(
        self,
        request_id: str,
        *,
        layer_page_counts: dict[int, int],
        row_metadata_bytes: int = 0,
    ) -> None:
        """Install a request with all conserved layer/page owners on P."""
        if not request_id:
            raise ValueError("request_id must be non-empty")
        if row_metadata_bytes < 0:
            raise ValueError("row_metadata_bytes must be non-negative")
        with self._lock:
            old_bytes = getattr(self, "_row_bytes", {}).get(request_id, 0)
            if old_bytes:
                self._row_metadata_bytes -= old_bytes
            projected = self._row_metadata_bytes + row_metadata_bytes
            if self.row_metadata_max_bytes and projected > self.row_metadata_max_bytes:
                self._row_metadata_bytes += old_bytes
                raise MemoryError(
                    "Unified KV row metadata cap exceeded: "
                    f"requested={projected}, cap={self.row_metadata_max_bytes}"
                )
            if not hasattr(self, "_row_bytes"):
                self._row_bytes = {}
            for layer_index, page_count in layer_page_counts.items():
                if layer_index < 0 or page_count < 0:
                    raise ValueError("layer indexes and page counts must be valid")
                self._prompt_pages[(request_id, layer_index)] = page_count
                for page_id in range(page_count):
                    key = LogicalPageKey(request_id, layer_index, page_id)
                    if key in self._owners:
                        raise ValueError(f"request is already installed: {key!r}")
                    self._owners[key] = PoolOwnership.P_OWNED
            self._row_bytes[request_id] = row_metadata_bytes
            self._row_metadata_bytes = projected
            self._row_metadata_high_water = max(
                self._row_metadata_high_water, projected
            )

    def remove_request(self, request_id: str) -> None:
        """Remove a quiesced request and its row metadata."""
        with self._lock:
            if any(key.request_id == request_id for key in self._owners):
                raise RuntimeError("cannot remove a request with live ownership")
            if self._pending_for_request(request_id):
                raise RuntimeError("cannot remove a request with pending swaps")
            self._prompt_pages = {
                key: count
                for key, count in self._prompt_pages.items()
                if key[0] != request_id
            }
            row_bytes = getattr(self, "_row_bytes", {})
            self._row_metadata_bytes -= row_bytes.pop(request_id, 0)

    def complete_warm_handoff(
        self,
        request_id: str,
        warm_pages_by_layer: dict[int, set[int] | list[int] | tuple[int, ...]],
    ) -> int:
        """Transfer warm pages from P to D idempotently."""
        with self._lock:
            moved = 0
            for layer_index, page_ids in warm_pages_by_layer.items():
                for page_id in page_ids:
                    key = LogicalPageKey(request_id, layer_index, int(page_id))
                    self._require_page(key)
                    if (request_id, layer_index, page_id) in self._warm_released:
                        self._duplicate_warm_pages += 1
                        continue
                    if self._owners[key] != PoolOwnership.P_OWNED:
                        raise RuntimeError(f"warm page is not P-owned: {key!r}")
                    self._owners[key] = PoolOwnership.D_OWNED
                    self._warm_released.add((request_id, layer_index, page_id))
                    moved += 1
            return moved

    def prepare_swap(self, swap: PendingSwap) -> None:
        """Reserve a swap without changing ownership or D's block table."""
        with self._lock:
            if swap.key in self._pending:
                raise RuntimeError(f"duplicate pending swap: {swap.key!r}")
            incoming = LogicalPageKey(
                swap.request_id, swap.layer_index, swap.incoming_page_id
            )
            victim = LogicalPageKey(
                swap.request_id, swap.layer_index, swap.victim_page_id
            )
            self._require_page(incoming)
            self._require_page(victim)
            if self._owners[incoming] != PoolOwnership.P_OWNED:
                raise RuntimeError("incoming page must be P-owned")
            if self._owners[victim] != PoolOwnership.D_OWNED:
                raise RuntimeError("victim page must be D-owned")
            if self._scratch_pages >= self.scratch_capacity:
                raise MemoryError("writeback scratch capacity exhausted")
            self._pending[swap.key] = swap
            self._scratch_pages += 1

    def commit_p(self, swap_key: tuple[str, int, int, int]) -> PendingSwap:
        """Publish P ownership after the destination payload is visible."""
        with self._lock:
            swap = self._get_pending(swap_key)
            if swap.phase == PendingSwapPhase.P_COMMITTED:
                return swap
            incoming = LogicalPageKey(
                swap.request_id, swap.layer_index, swap.incoming_page_id
            )
            victim = LogicalPageKey(
                swap.request_id, swap.layer_index, swap.victim_page_id
            )
            if self._owners[incoming] != PoolOwnership.P_OWNED:
                raise RuntimeError("incoming page changed before P commit")
            if self._owners[victim] != PoolOwnership.D_OWNED:
                raise RuntimeError("victim page changed before P commit")
            self._owners[incoming] = PoolOwnership.D_OWNED
            self._owners[victim] = PoolOwnership.P_OWNED
            committed = replace(swap, phase=PendingSwapPhase.P_COMMITTED)
            self._pending[swap_key] = committed
            return committed

    def commit_d(self, swap_key: tuple[str, int, int, int]) -> None:
        """Expose the swapped mapping on D and recycle its scratch slot."""
        with self._lock:
            swap = self._get_pending(swap_key)
            if swap.phase != PendingSwapPhase.P_COMMITTED:
                raise RuntimeError("D commit requires P commit")
            del self._pending[swap_key]
            self._scratch_pages -= 1

    def set_staging_pages(self, pages: int) -> None:
        """Set current staging usage, enforcing its configured bound."""
        if pages < 0 or pages > self.staging_capacity:
            raise ValueError("staging page usage exceeds configured capacity")
        with self._lock:
            self._staging_pages = pages

    def record_transient_fallback(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        with self._lock:
            self._transient_fallbacks += count

    def record_bounded_wait(self, elapsed_ns: int) -> None:
        if elapsed_ns < 0:
            raise ValueError("elapsed_ns must be non-negative")
        with self._lock:
            self._bounded_wait_count += 1
            self._bounded_wait_time_ns += elapsed_ns

    def snapshot(self) -> PoolAccountingSnapshot:
        """Return aggregate ownership and transport metrics."""
        with self._lock:
            p_owned = sum(
                owner == PoolOwnership.P_OWNED for owner in self._owners.values()
            )
            d_owned = sum(
                owner == PoolOwnership.D_OWNED for owner in self._owners.values()
            )
            prepared = sum(
                swap.phase == PendingSwapPhase.PREPARED
                for swap in self._pending.values()
            )
            p_committed = sum(
                swap.phase == PendingSwapPhase.P_COMMITTED
                for swap in self._pending.values()
            )
            return PoolAccountingSnapshot(
                p_owned_prompt_pages=p_owned,
                d_owned_prompt_pages=d_owned,
                prompt_pages=len(self._owners),
                prepared_pending_swaps=prepared,
                p_committed_pending_swaps=p_committed,
                staging_pages_in_use=self._staging_pages,
                scratch_pages_in_use=self._scratch_pages,
                transient_admission_fallbacks=self._transient_fallbacks,
                bounded_wait_count=self._bounded_wait_count,
                bounded_wait_time_ns=self._bounded_wait_time_ns,
                duplicate_warm_pages=self._duplicate_warm_pages,
                high_water_row_metadata_bytes=self._row_metadata_high_water,
                row_metadata_bytes=self._row_metadata_bytes,
            )

    def assert_conserved(self) -> None:
        """Assert unique prompt ownership and bounded transport usage."""
        with self._lock:
            if len(self._owners) != sum(self._prompt_pages.values()):
                raise AssertionError("prompt page registration is inconsistent")
            if not all(owner in PoolOwnership for owner in self._owners.values()):
                raise AssertionError("unknown page owner")
            if self._staging_pages > self.staging_capacity:
                raise AssertionError("staging capacity exceeded")
            if self._scratch_pages > self.scratch_capacity:
                raise AssertionError("scratch capacity exceeded")
            if (
                self.row_metadata_max_bytes
                and self._row_metadata_bytes > self.row_metadata_max_bytes
            ):
                raise AssertionError("row metadata capacity exceeded")

    def layer_snapshot(self) -> dict[tuple[str, int], Counter[PoolOwnership]]:
        """Return ownership counts independently for every request/layer."""
        with self._lock:
            result: dict[tuple[str, int], Counter[PoolOwnership]] = {}
            for key, owner in self._owners.items():
                result.setdefault((key.request_id, key.layer_index), Counter())[
                    owner
                ] += 1
            return result

    def _require_page(self, key: LogicalPageKey) -> None:
        if key not in self._owners:
            raise KeyError(f"unknown conserved page: {key!r}")

    def _get_pending(self, key: tuple[str, int, int, int]) -> PendingSwap:
        try:
            return self._pending[key]
        except KeyError as exc:
            raise KeyError(f"unknown pending swap: {key!r}") from exc

    def _pending_for_request(self, request_id: str) -> tuple[PendingSwap, ...]:
        return tuple(
            swap for swap in self._pending.values() if swap.request_id == request_id
        )
