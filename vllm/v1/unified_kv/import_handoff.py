# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests a producer imports from another producer's finished prefill.

A standalone prefill engine (no paired consumer) computes the prompt and hands
it off as usual. The paired producer then pulls every block of that request
over NIXL (``do_remote_prefill``), recomputes the last prompt token and hands
the request to its consumer (``do_remote_decode``) as if it had computed it.

That last-token step is a one-token row, for which the sparse indexer records
no warm top-k, so the handoff reuses the source producer's warm pages. They are
logical page ids, valid on any engine with the same layer split and page sizes.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.v1.unified_kv.handoff import coerce_unified_kv_request_handoff

if TYPE_CHECKING:
    from vllm.v1.unified_kv.c4a_permutation import ProducerLayerGeometry

UKV_IMPORT_PARAM = "ukv_import"
UKV_IMPORT_HANDOFF_PARAM = "ukv_import_handoff"


def is_unified_kv_import(kv_transfer_params: Mapping[str, Any] | None) -> bool:
    return bool(kv_transfer_params and kv_transfer_params.get(UKV_IMPORT_PARAM))


def imported_warm_pages(
    kv_transfer_params: Mapping[str, Any],
    geometry: "ProducerLayerGeometry",
    num_prompt_tokens: int,
) -> dict[str, np.ndarray]:
    """The source producer's warm pages for this engine's partial layers.

    Raises:
        ValueError: The source handoff is missing or was built for a different
            layer set, page geometry or prompt length.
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
