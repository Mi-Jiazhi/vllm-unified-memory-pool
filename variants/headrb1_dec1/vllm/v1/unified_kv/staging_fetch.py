# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Connector-neutral contracts for Unified KV staging fetches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, kw_only=True)
class StagingPageGeometry:
    """Byte geometry for one layer's remote storage pages."""

    storage_block_size: int
    payload_bytes: int
    source_slot_bytes: int
    destination_slot_bytes: int

    def __post_init__(self) -> None:
        for name, value in (
            ("storage_block_size", self.storage_block_size),
            ("payload_bytes", self.payload_bytes),
            ("source_slot_bytes", self.source_slot_bytes),
            ("destination_slot_bytes", self.destination_slot_bytes),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if self.payload_bytes > self.source_slot_bytes:
            raise ValueError("payload_bytes cannot exceed source_slot_bytes.")
        if self.payload_bytes > self.destination_slot_bytes:
            raise ValueError("payload_bytes cannot exceed destination_slot_bytes.")


@dataclass(frozen=True, kw_only=True)
class StagingPageRequest:
    """Materialize one remote logical page into one staging slot."""

    request_id: str
    layer_name: str
    namespace_id: int
    logical_page_id: int
    staging_slot: int
    fetch_epoch: int
    request_generation: int = 0

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id cannot be empty.")
        if not self.layer_name:
            raise ValueError("layer_name cannot be empty.")
        for name, value in (
            ("namespace_id", self.namespace_id),
            ("logical_page_id", self.logical_page_id),
            ("staging_slot", self.staging_slot),
            ("fetch_epoch", self.fetch_epoch),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")


class StagingFetchTicket(Protocol):
    """One submitted page batch whose completion can be waited and released.

    ``order_stream``/``check_fault`` split ``wait`` so latency-critical
    callers can enqueue consumers before the host observes completion;
    tickets that only implement ``wait`` are still accepted (full wait).
    """

    def order_stream(self) -> None: ...

    def check_fault(self) -> None: ...

    def wait(self, timeout_s: float | None = None) -> None: ...

    def close(self) -> None: ...


class UnifiedKVStagingFetchBackend(Protocol):
    """Transport backend that writes remote pages directly into an arena."""

    @property
    def layer_geometries(self) -> Mapping[str, StagingPageGeometry]: ...

    def submit_batch(
        self,
        pages: Sequence[StagingPageRequest],
    ) -> StagingFetchTicket: ...

    def finish_requests(self, finished_req_ids: set[str]) -> None: ...
