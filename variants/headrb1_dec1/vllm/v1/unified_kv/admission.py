# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only worker-to-scheduler admission metadata for Unified KV."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.unified_kv.decode_cache import AdmissionPlan
from vllm.v1.unified_kv.residency import ResidencyKey

AdmissionAction = Literal["staging_only", "install"]
ReplacementCommandPhase = Literal["prepare", "commit", "rollback"]
ReplacementResultPhase = Literal["committed", "copied", "aborted"]


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    """A validated result for one fetched logical page."""

    request_id: str
    namespace_id: int
    layer_name: str
    logical_page_id: int
    action: AdmissionAction
    copy_completed: bool
    target_block_id: int | None
    victim_logical_page_id: int | None
    fetch_epoch: int
    staged_version: int
    victim_version: int | None
    staged_score: float | None
    victim_score: float | None
    worker_step: int
    victim_fetch_epoch: int | None = None
    victim_request_id: str | None = None
    victim_request_generation: int = 0
    replacement_phase: ReplacementResultPhase = "committed"
    # Request lifecycle generation. Zero is the legacy wire value.
    request_generation: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.layer_name, str) or not self.layer_name:
            raise ValueError("layer_name must be a non-empty string")
        for name in (
            "namespace_id",
            "logical_page_id",
            "fetch_epoch",
            "staged_version",
            "worker_step",
            "request_generation",
            "victim_request_generation",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

        if self.action not in ("staging_only", "install"):
            raise ValueError(f"unsupported admission action: {self.action!r}")
        if not isinstance(self.copy_completed, bool):
            raise ValueError("copy_completed must be a bool")

        target = self.target_block_id
        if target is not None and (
            isinstance(target, bool) or not isinstance(target, int) or target < 0
        ):
            raise ValueError("target_block_id must be None or a non-negative integer")
        if self.action == "staging_only":
            if self.copy_completed or target is not None:
                raise ValueError(
                    "staging_only requires copy_completed=False and no target block"
                )
        elif not self.copy_completed or target is None:
            raise ValueError("install requires copy_completed=True and a target block")

        victim_page = self.victim_logical_page_id
        if victim_page is not None and (
            isinstance(victim_page, bool)
            or not isinstance(victim_page, int)
            or victim_page < 0
        ):
            raise ValueError(
                "victim_logical_page_id must be None or a non-negative integer"
            )
        victim_version = self.victim_version
        if victim_version is not None and (
            isinstance(victim_version, bool)
            or not isinstance(victim_version, int)
            or victim_version < 0
        ):
            raise ValueError("victim_version must be None or a non-negative integer")
        victim_epoch = self.victim_fetch_epoch
        if victim_epoch is not None and (
            isinstance(victim_epoch, bool)
            or not isinstance(victim_epoch, int)
            or victim_epoch < 0
        ):
            raise ValueError(
                "victim_fetch_epoch must be None or a non-negative integer"
            )

        for name in ("staged_score", "victim_score"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"{name} must be numeric or None")
        if self.victim_request_id is not None and not self.victim_request_id:
            raise ValueError("victim_request_id must be non-empty")
        if self.victim_logical_page_id is None and self.victim_request_id is not None:
            raise ValueError("victim_request_id requires victim metadata")
        if self.replacement_phase not in ("committed", "copied", "aborted"):
            raise ValueError("replacement_phase must be committed, copied, or aborted")
        if self.replacement_phase != "committed" and (
            self.victim_logical_page_id is None or self.victim_request_id is None
        ):
            raise ValueError(
                "non-committed replacement results require victim metadata"
            )

    @property
    def identity(self) -> tuple[str, int, int, str, int, int]:
        """Return the request/page identity used for aggregation."""
        return (
            self.request_id,
            self.namespace_id,
            self.request_generation,
            self.layer_name,
            self.logical_page_id,
            self.fetch_epoch,
        )


def admission_command_from_result(
    result: AdmissionResult,
    *,
    phase: ReplacementCommandPhase,
) -> AdmissionCommand:
    """Create a worker finalize command from a copied/aborted result."""
    if result.action != "install" or result.victim_logical_page_id is None:
        raise ValueError("result is not a victim replacement result")
    if result.victim_request_id is None or result.victim_version is None:
        raise ValueError("replacement result is missing victim identity")
    return AdmissionCommand(
        request_id=result.request_id,
        namespace_id=result.namespace_id,
        layer_name=result.layer_name,
        logical_page_id=result.logical_page_id,
        staging_fetch_epoch=result.fetch_epoch,
        staged_version=result.staged_version,
        target_block_id=result.target_block_id,
        victim_logical_page_id=result.victim_logical_page_id,
        victim_version=result.victim_version,
        victim_fetch_epoch=result.victim_fetch_epoch,
        staged_score=result.staged_score,
        victim_score=result.victim_score,
        request_generation=result.request_generation,
        replacement_phase=phase,
        victim_request_id=result.victim_request_id,
        victim_request_generation=result.victim_request_generation,
    )


@dataclass(frozen=True, slots=True)
class UnifiedKVAdmissionWorkerMetadata(KVConnectorWorkerMetadata):
    """CPU-only admission results and retained-page candidates for one step."""

    results: tuple[AdmissionResult, ...]
    staged_candidates: tuple[AdmissionResult, ...] = ()

    def __post_init__(self) -> None:
        for name, values in (
            ("results", self.results),
            ("staged_candidates", self.staged_candidates),
        ):
            if not isinstance(values, tuple):
                raise TypeError(f"{name} must be a tuple")
            if not all(isinstance(result, AdmissionResult) for result in values):
                raise TypeError(f"{name} must contain only AdmissionResult values")
        for result in self.staged_candidates:
            if (
                result.action != "staging_only"
                or result.copy_completed
                or result.target_block_id is not None
                or any(
                    value is not None
                    for value in (
                        result.victim_logical_page_id,
                        result.victim_version,
                        result.victim_fetch_epoch,
                        result.victim_score,
                    )
                )
            ):
                raise ValueError("staged_candidates must contain staging-only results")

    @staticmethod
    def _merge_results(
        values: tuple[AdmissionResult, ...], label: str
    ) -> tuple[AdmissionResult, ...]:
        merged: dict[tuple[str, int, str, int, int], AdmissionResult] = {}
        for result in values:
            existing = merged.get(result.identity)
            if existing is None:
                merged[result.identity] = result
            elif existing != result:
                raise ValueError(
                    f"Conflicting Unified KV admission {label} for "
                    f"identity={result.identity!r}."
                )
        return tuple(sorted(merged.values(), key=lambda result: result.identity))

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> UnifiedKVAdmissionWorkerMetadata:
        if not isinstance(other, UnifiedKVAdmissionWorkerMetadata):
            raise TypeError(
                "Cannot aggregate Unified KV admission metadata with "
                f"{type(other).__name__}."
            )
        return UnifiedKVAdmissionWorkerMetadata(
            results=self._merge_results((*self.results, *other.results), "results"),
            staged_candidates=self._merge_results(
                (*self.staged_candidates, *other.staged_candidates),
                "staged candidates",
            ),
        )


@dataclass(frozen=True, slots=True)
class AdmissionCommand:
    """A scheduler command to promote one staged logical page.

    ``target_block_id`` is a persistent KV block id, whereas
    ``victim_logical_page_id`` identifies the logical page being evicted.  They
    intentionally belong to different id spaces.
    """

    request_id: str
    namespace_id: int
    layer_name: str
    logical_page_id: int
    staging_fetch_epoch: int
    staged_version: int
    target_block_id: int
    victim_logical_page_id: int | None = None
    victim_version: int | None = None
    victim_fetch_epoch: int | None = None
    staged_score: float | None = None
    victim_score: float | None = None
    request_generation: int = 0
    replacement_phase: ReplacementCommandPhase = "prepare"
    victim_request_id: str | None = None
    victim_request_generation: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.layer_name, str) or not self.layer_name:
            raise ValueError("layer_name must be a non-empty string")

        for name in (
            "namespace_id",
            "logical_page_id",
            "staging_fetch_epoch",
            "staged_version",
            "target_block_id",
            "request_generation",
            "victim_request_generation",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

        for name in (
            "victim_logical_page_id",
            "victim_version",
            "victim_fetch_epoch",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be None or a non-negative integer")

        for name in ("staged_score", "victim_score"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"{name} must be numeric or None")
        if self.replacement_phase not in ("prepare", "commit", "rollback"):
            raise ValueError("replacement_phase must be prepare, commit, or rollback")
        if self.replacement_phase == "prepare" and (
            self.victim_logical_page_id is not None and self.victim_version is None
        ):
            raise ValueError("victim metadata requires victim_version")
        if self.victim_request_id is not None and not self.victim_request_id:
            raise ValueError("victim_request_id must be non-empty")
        if self.victim_logical_page_id is None and self.victim_request_id is not None:
            raise ValueError("victim_request_id requires victim page metadata")
        if self.replacement_phase != "prepare" and (
            self.victim_logical_page_id is None or self.victim_version is None
        ):
            raise ValueError("finalize replacement commands require victim metadata")

    @property
    def identity(self) -> tuple[str, int, int, str, int, int]:
        """Return the request/page identity used for command aggregation."""
        return (
            self.request_id,
            self.namespace_id,
            self.request_generation,
            self.layer_name,
            self.logical_page_id,
            self.staging_fetch_epoch,
        )


def admission_command_from_plan(
    plan: AdmissionPlan, layer_name: str
) -> AdmissionCommand | None:
    """Convert a validated admission plan to a worker command."""
    if not isinstance(plan, AdmissionPlan) or plan.action != "install":
        return None
    target_block_id = plan.target_block_id
    staged_version = plan.expected_staged_version
    staged_epoch = plan.expected_staged_epoch
    staged_key = plan.staged_key
    if (
        isinstance(target_block_id, bool)
        or not isinstance(target_block_id, int)
        or target_block_id < 0
        or isinstance(staged_version, bool)
        or not isinstance(staged_version, int)
        or staged_version < 0
        or isinstance(staged_epoch, bool)
        or not isinstance(staged_epoch, int)
        or staged_epoch < 0
        or not isinstance(staged_key, ResidencyKey)
        or not isinstance(staged_key.request_id, str)
        or not staged_key.request_id
        or isinstance(staged_key.namespace_id, bool)
        or not isinstance(staged_key.namespace_id, int)
        or staged_key.namespace_id < 0
        or isinstance(staged_key.logical_page_id, bool)
        or not isinstance(staged_key.logical_page_id, int)
        or staged_key.logical_page_id < 0
        or isinstance(staged_key.request_generation, bool)
        or not isinstance(staged_key.request_generation, int)
        or staged_key.request_generation < 0
    ):
        return None
    if plan.victim_key is not None and (
        plan.victim_key.namespace_id != staged_key.namespace_id
        or plan.victim_key.logical_page_id < 0
        or plan.expected_victim_version is None
    ):
        return None

    return AdmissionCommand(
        request_id=staged_key.request_id,
        namespace_id=staged_key.namespace_id,
        layer_name=layer_name,
        request_generation=staged_key.request_generation,
        logical_page_id=staged_key.logical_page_id,
        staging_fetch_epoch=staged_epoch,
        staged_version=staged_version,
        target_block_id=target_block_id,
        victim_logical_page_id=(
            None if plan.victim_key is None else plan.victim_key.logical_page_id
        ),
        victim_version=plan.expected_victim_version,
        victim_fetch_epoch=plan.expected_victim_epoch,
        victim_request_id=(
            None if plan.victim_key is None else plan.victim_key.request_id
        ),
        victim_request_generation=(
            0 if plan.victim_key is None else plan.victim_key.request_generation
        ),
        victim_score=plan.victim_score,
        staged_score=plan.staged_score,
    )


# Keep the conversion spelling parallel to ``make_admission_plan``.
make_admission_command = admission_command_from_plan


@dataclass(frozen=True, slots=True)
class UnifiedKVAdmissionCommandMetadata(KVConnectorMetadata):
    """CPU-only scheduler-to-worker admission commands for one engine step."""

    commands: tuple[AdmissionCommand, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.commands, tuple):
            raise TypeError("commands must be a tuple")
        if not all(isinstance(command, AdmissionCommand) for command in self.commands):
            raise TypeError("commands must contain only AdmissionCommand values")

    def aggregate(
        self, other: UnifiedKVAdmissionCommandMetadata
    ) -> UnifiedKVAdmissionCommandMetadata:
        if not isinstance(other, UnifiedKVAdmissionCommandMetadata):
            raise TypeError(
                "Cannot aggregate Unified KV admission command metadata with "
                f"{type(other).__name__}."
            )

        merged: dict[tuple[str, int, str, int, int], AdmissionCommand] = {}
        for command in (*self.commands, *other.commands):
            existing = merged.get(command.identity)
            if existing is None:
                merged[command.identity] = command
            elif existing != command:
                raise ValueError(
                    "Conflicting Unified KV admission commands for "
                    f"identity={command.identity!r}."
                )

        return UnifiedKVAdmissionCommandMetadata(
            commands=tuple(
                sorted(merged.values(), key=lambda command: command.identity)
            )
        )


# Short aliases keep the scheduler-side protocol name convenient without
# creating a second wire type.
UnifiedKVAdmissionMetadata = UnifiedKVAdmissionCommandMetadata


@dataclass(slots=True)
class UnifiedKVAdmissionRuntimeCounters:
    """CPU-only runtime counters for one Unified KV admission interval.

    Event counters are additive when intervals from several workers are merged.
    ``retained_occupancy`` is a point-in-time count and is additive across
    workers, which makes a merged snapshot describe the total worker-owned
    staging occupancy.
    """

    candidate_total: int = 0
    install_ack_total: int = 0
    candidate_dedup: int = 0
    install_ack_dedup: int = 0
    worker_copy: int = 0
    copy_bytes: int = 0
    worker_retained: int = 0
    worker_rejected: int = 0
    selection_duplicate_pages: int = 0
    backend_duplicate_reads: int = 0
    duplicate_read: int = 0
    retained_hit: int = 0
    retained_release: int = 0
    retained_occupancy: int = 0
    retained_peak: int = 0

    def snapshot(self) -> UnifiedKVAdmissionRuntimeCounters:
        """Return an independent snapshot without changing this counter."""
        return replace(self)

    def merge(
        self,
        other: UnifiedKVAdmissionRuntimeCounters | dict[str, int],
    ) -> UnifiedKVAdmissionRuntimeCounters:
        """Add another worker interval into this counter and return ``self``."""
        if isinstance(other, dict):
            other = UnifiedKVAdmissionRuntimeCounters.from_dict(other)
        if not isinstance(other, UnifiedKVAdmissionRuntimeCounters):
            raise TypeError(
                "Cannot merge Unified KV admission counters with "
                f"{type(other).__name__}."
            )
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))
        return self

    def is_empty(self) -> bool:
        """Return whether this interval has no observations."""
        return not any(getattr(self, name) for name in self.__dataclass_fields__)

    def as_dict(self) -> dict[str, int]:
        """Return the serializable representation used by connector stats."""
        return {name: int(getattr(self, name)) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, values: dict[str, int]) -> UnifiedKVAdmissionRuntimeCounters:
        """Build counters from a serialized interval, tolerating old fields."""
        return cls(
            **{
                name: int(values.get(name, 0))
                for name in cls.__dataclass_fields__
                if name in values
            }
        )

    # Explicit method names keep callback call sites self-documenting while
    # retaining a compact counter representation.
    def record_candidate(self, count: int = 1) -> None:
        self.candidate_total += count

    def record_install_ack(self, count: int = 1) -> None:
        self.install_ack_total += count

    def record_candidate_dedup(self, count: int = 1) -> None:
        self.candidate_dedup += count

    def record_install_ack_dedup(self, count: int = 1) -> None:
        self.install_ack_dedup += count

    def record_worker_copy(self, count: int = 1, payload_bytes: int = 0) -> None:
        self.worker_copy += count
        self.copy_bytes += payload_bytes

    def record_worker_retained(self, count: int = 1) -> None:
        self.worker_retained += count

    def record_worker_rejected(self, count: int = 1) -> None:
        self.worker_rejected += count

    def record_selection_duplicate_pages(self, count: int = 1) -> None:
        self.selection_duplicate_pages += count
        self.duplicate_read += count

    record_duplicate_read = record_selection_duplicate_pages

    def record_backend_duplicate_reads(self, count: int = 1) -> None:
        self.backend_duplicate_reads += count

    def record_retained_hit(self, count: int = 1) -> None:
        self.retained_hit += count

    def record_retained_release(self, count: int = 1) -> None:
        self.retained_release += count

    def set_retained_occupancy(self, value: int) -> None:
        self.retained_occupancy = value
        self.retained_peak = max(self.retained_peak, value)

    @property
    def candidate_dedup_count(self) -> int:
        return self.candidate_dedup

    @property
    def install_ack_dedup_count(self) -> int:
        return self.install_ack_dedup

    @property
    def worker_copy_count(self) -> int:
        return self.worker_copy

    @property
    def worker_retained_count(self) -> int:
        return self.worker_retained

    @property
    def worker_rejected_count(self) -> int:
        return self.worker_rejected

    @property
    def duplicate_reads(self) -> int:
        return self.duplicate_read

    @property
    def retained_hits(self) -> int:
        return self.retained_hit

    @property
    def retained_releases(self) -> int:
        return self.retained_release
