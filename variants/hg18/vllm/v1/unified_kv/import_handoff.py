# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests a co-located producer imports from a standalone producer's prefill.

A standalone prefill engine (no paired consumer) computes the full prompt,
optionally exports pre-swap homogeneous prefixes to Mooncake Store and executes
source-side C4A ``swap_packed_slots`` in place, then returns its handoff. The
paired producer pulls every unique physical frame over NIXL RDMA, mirrors any
source-side C4A row permutation in CPU metadata without running a forward pass
or GPU swap, and hands the request off to its co-located consumer.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.v1.unified_kv.handoff import coerce_unified_kv_request_handoff

if TYPE_CHECKING:
    from vllm.v1.unified_kv.c4a_permutation import ProducerLayerGeometry

UKV_IMPORT_PARAM = "ukv_import"
UKV_IMPORT_HANDOFF_PARAM = "ukv_import_handoff"
UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM = "ukv_import_c4a_bundle_frames"
UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM = "ukv_import_c4a_first_private_page"


def is_unified_kv_import(kv_transfer_params: Mapping[str, Any] | None) -> bool:
    """Return whether ``kv_transfer_params`` marks an imported request."""
    return bool(kv_transfer_params and kv_transfer_params.get(UKV_IMPORT_PARAM))


def imported_warm_pages(
    kv_transfer_params: Mapping[str, Any],
    geometry: "ProducerLayerGeometry",
    num_prompt_tokens: int,
) -> dict[str, np.ndarray]:
    """Validate and return the source producer's warm pages per partial layer.

    Raises:
        ValueError: If the source handoff is missing or was built for a
            different layer set, page geometry, or prompt length.
    """
    if UKV_IMPORT_HANDOFF_PARAM not in kv_transfer_params:
        raise ValueError(f"imported request has no {UKV_IMPORT_HANDOFF_PARAM!r}")
    source = coerce_unified_kv_request_handoff(
        kv_transfer_params[UKV_IMPORT_HANDOFF_PARAM]
    )
    page_counts = geometry.logical_page_count_by_layer(num_prompt_tokens)
    warm: dict[str, np.ndarray] = {}
    for layer_name in sorted(geometry.partial_layers):
        if layer_name not in source.warm_pages_by_layer:
            raise ValueError(f"source handoff has no warm pages for {layer_name!r}")
        source_pages = source.logical_page_count_by_layer.get(layer_name)
        if source_pages != page_counts[layer_name]:
            raise ValueError(
                f"source handoff has {source_pages} pages for {layer_name!r}, "
                f"expected {page_counts[layer_name]}"
            )
        page_size = geometry.storage_page_size_by_layer[layer_name]
        if source.storage_page_size_by_layer.get(layer_name) != page_size:
            raise ValueError(f"storage page size of {layer_name!r} differs")
        pages = np.asarray(source.warm_pages_by_layer[layer_name], dtype=np.int64)
        if pages.size and (pages.min() < 0 or pages.max() >= page_counts[layer_name]):
            raise ValueError(f"warm page out of range for {layer_name!r}")
        warm[layer_name] = pages
    return warm


def imported_c4a_bundle_frames(
    kv_transfer_params: Mapping[str, Any] | None,
    expected_num_pages: int | None = None,
) -> tuple[tuple[int, ...], int] | None:
    """Return ``(bundle_frames, first_private_page)`` if source pre-permuted C4A.

    Raises:
        ValueError: If source C4A bundle metadata is malformed or out of bounds.
    """
    if not kv_transfer_params:
        return None
    raw_frames = kv_transfer_params.get(UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM)
    if raw_frames is None:
        return None
    if not isinstance(raw_frames, Sequence) or isinstance(raw_frames, (str, bytes)):
        raise ValueError(
            f"{UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM!r} must be an integer sequence"
        )
    frames = tuple(int(b) for b in raw_frames)
    if any(b < 0 for b in frames):
        raise ValueError(f"{UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM!r} has negative block")
    if expected_num_pages is not None and len(frames) != expected_num_pages:
        raise ValueError(
            f"{UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM!r} has {len(frames)} frames, "
            f"expected {expected_num_pages}"
        )
    first_private_page = int(
        kv_transfer_params.get(UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM, 0)
    )
    if not 0 <= first_private_page <= len(frames):
        raise ValueError(
            f"{UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM!r}={first_private_page} "
            f"outside [0, {len(frames)}]"
        )
    return frames, first_private_page
