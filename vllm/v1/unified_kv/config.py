# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration helpers for generic Unified KV."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from vllm.v1.unified_kv.warm_pages import UnifiedKVWarmPolicy

UnifiedKVRole = Literal["auto", "producer", "consumer"]
UnifiedKVPagePlacement = Literal["scheduler", "worker"]
UnifiedKVCSAStoragePageSize = Literal[16, 32, 64]

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", ""}
_WARM_POLICIES = {"all", "stride", "recent", "score_topk"}
_ROLES = {"auto", "producer", "consumer"}
_PAGE_PLACEMENTS = {"scheduler", "worker"}
_CSA_STORAGE_PAGE_SIZES = {16, 32, 64}
_DEFAULT_STAGING_MAX_BYTES = 512 * 1024 * 1024
_DEFAULT_RETAINED_PAGE_BUDGET = 0
_DEFAULT_RETAINED_TTL_EVENTS = 0
_DEFAULT_REPLACEMENT_ENABLED = False
_DEFAULT_REPLACEMENT_SCRATCH_PAGES = 0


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


def _parse_optional_bool(env: Mapping[str, str], name: str) -> bool | None:
    """Parse a tri-state boolean: unset -> None, else a strict bool."""
    raw = env.get(name, "").strip().lower()
    if raw == "":
        return None
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}: {raw!r}. Expected one of "
        "0, 1, false, true, no, yes, off, on."
    )


def _parse_nonnegative_int(
    env: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = _get(env, name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}.") from exc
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
    raw = _get(env, "UNIFIED_KV_RESIDENT_PAGE_RATIO", "0.5")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid floating-point value for UNIFIED_KV_RESIDENT_PAGE_RATIO: {raw!r}."
        ) from exc
    if not 0.0 < value <= 1.0:
        raise ValueError(
            f"UNIFIED_KV_RESIDENT_PAGE_RATIO must be in (0, 1], got {value}."
        )
    return value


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
    resident_page_ratio: float = 0.5
    warm_policy: UnifiedKVWarmPolicy = "all"
    warm_page_budget: int = 0
    stride: int = 1
    dry_run: bool = False
    allow_remote_blocks: bool = False
    require_handoff: bool = False
    csa_storage_page_size: UnifiedKVCSAStoragePageSize = 64
    staging_max_bytes: int = _DEFAULT_STAGING_MAX_BYTES
    retained_page_budget: int = _DEFAULT_RETAINED_PAGE_BUDGET
    retained_ttl_events: int = _DEFAULT_RETAINED_TTL_EVENTS
    replacement_enabled: bool = _DEFAULT_REPLACEMENT_ENABLED
    replacement_scratch_pages: int = _DEFAULT_REPLACEMENT_SCRATCH_PAGES
    peer_fetch_enabled: bool = False
    peer_fetch_use_tma: bool | None = None
    record_runtime_metrics: bool = False

    def __post_init__(self) -> None:
        if self.page_placement not in _PAGE_PLACEMENTS:
            raise ValueError(
                "page_placement must be scheduler or worker, got "
                f"{self.page_placement!r}."
            )
        if not 0.0 < self.resident_page_ratio <= 1.0:
            raise ValueError(
                "resident_page_ratio must be in (0, 1], got "
                f"{self.resident_page_ratio}."
            )
        if self.staging_max_bytes <= 0:
            raise ValueError(
                f"staging_max_bytes must be positive, got {self.staging_max_bytes}."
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
        """Return the initial resident-page count for one request/layer."""
        logical_pages = max(0, int(logical_pages))
        if logical_pages == 0:
            return 0
        if self.warm_policy == "all":
            return logical_pages
        pages = max(1, math.ceil(logical_pages * self.resident_page_ratio))
        if self.warm_page_budget > 0:
            pages = min(pages, self.warm_page_budget)
        return min(logical_pages, pages)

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
        so the surrounding model must use piecewise/breakable capture.
        """
        return self.split_attention_enabled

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


def get_unified_kv_config(
    env: Mapping[str, str] | None = None,
) -> UnifiedKVConfig:
    """Parse Unified KV configuration from an environment mapping."""
    env = os.environ if env is None else env
    enabled = _parse_bool(env, "UNIFIED_KV", default=False)
    return UnifiedKVConfig(
        enabled=enabled,
        role=_parse_role(env),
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
        staging_max_bytes=_parse_positive_int(
            env, "UNIFIED_KV_STAGING_MAX_BYTES", _DEFAULT_STAGING_MAX_BYTES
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
        peer_fetch_enabled=_parse_bool(env, "UNIFIED_KV_PEER_FETCH", default=False),
        peer_fetch_use_tma=_parse_optional_bool(env, "UNIFIED_KV_PEER_FETCH_USE_TMA"),
        record_runtime_metrics=_parse_bool(
            env, "UNIFIED_KV_RECORD_RUNTIME_METRICS", default=False
        ),
    )
