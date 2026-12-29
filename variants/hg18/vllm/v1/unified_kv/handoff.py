# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serializable per-layer Unified KV producer/consumer metadata."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import msgspec

from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageCandidate
from vllm.v1.unified_kv.warm_pages import select_warm_pages_by_layer

UNIFIED_KV_HANDOFF_PARAM = "unified_kv_handoff"


class UnifiedKVRequestHandoff(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    """Layer-qualified warm metadata exchanged across connector boundaries."""

    request_id: str
    warm_pages_by_layer: dict[str, list[int]]
    logical_page_count_by_layer: dict[str, int]
    storage_page_size_by_layer: dict[str, int]
    remote_owner_by_layer: dict[str, str | None]
    transfer_mode_by_layer: dict[str, str]
    request_generation: int = 0
    handoff_epoch: int = 0
    # True when producer C4A slot swaps are dispatched asynchronously and the
    # consumer worker must check per-rank C4ASwapReadyTable before NIXL-reading
    # partial C4A warm pages.
    c4a_swap_pending: bool = False


_HANDOFF_DECODE_CACHE: OrderedDict[int, tuple[object, UnifiedKVRequestHandoff]] = (
    OrderedDict()
)
_HANDOFF_DECODE_CACHE_MAX = 256


def coerce_unified_kv_request_handoff(
    value: object,
) -> UnifiedKVRequestHandoff:
    """Decode a handoff from its connector-neutral wire representation."""
    if isinstance(value, UnifiedKVRequestHandoff):
        return value
    if isinstance(value, bytes):
        return msgspec.msgpack.decode(value, type=UnifiedKVRequestHandoff)
    if isinstance(value, Mapping):
        key = id(value)
        cached = _HANDOFF_DECODE_CACHE.get(key)
        if cached is not None and cached[0] is value:
            _HANDOFF_DECODE_CACHE.move_to_end(key)
            return cached[1]
        decoded = msgspec.convert(
            value if type(value) is dict else dict(value),
            type=UnifiedKVRequestHandoff,
        )
        if type(value) is dict:
            _HANDOFF_DECODE_CACHE[key] = (value, decoded)
            if len(_HANDOFF_DECODE_CACHE) > _HANDOFF_DECODE_CACHE_MAX:
                _HANDOFF_DECODE_CACHE.popitem(last=False)
        return decoded
    raise TypeError(
        "Unified KV handoff must be a UnifiedKVRequestHandoff, msgpack "
        f"bytes, or mapping, got {type(value).__name__}."
    )


def get_unified_kv_request_handoff(
    kv_transfer_params: Mapping[str, Any] | None,
    *,
    request_id: str | None = None,
) -> UnifiedKVRequestHandoff | None:
    """Read and validate an optional handoff from KV-transfer parameters."""
    if not kv_transfer_params or UNIFIED_KV_HANDOFF_PARAM not in kv_transfer_params:
        return None
    handoff = coerce_unified_kv_request_handoff(
        kv_transfer_params[UNIFIED_KV_HANDOFF_PARAM]
    )
    if request_id is not None and handoff.request_id != request_id:
        raise ValueError(
            "Unified KV handoff request id mismatch: "
            f"{handoff.request_id!r} != {request_id!r}."
        )
    return handoff


def with_unified_kv_request_handoff(
    kv_transfer_params: Mapping[str, Any],
    handoff: UnifiedKVRequestHandoff,
) -> dict[str, Any]:
    """Return serializable KV-transfer parameters carrying the handoff."""
    result = dict(kv_transfer_params)
    result[UNIFIED_KV_HANDOFF_PARAM] = msgspec.to_builtins(handoff)
    return result


def build_unified_kv_request_handoff(
    *,
    request_id: str,
    candidates: Mapping[str, UnifiedKVWarmPageCandidate],
    layer_policies: Mapping[str, UnifiedKVLayerPolicy],
    logical_page_count_by_layer: Mapping[str, int],
    storage_page_size_by_layer: Mapping[str, int],
    remote_owner_by_layer: Mapping[str, str | None] | None = None,
    request_generation: int = 0,
    handoff_epoch: int = 0,
    partial_warm_pages: Mapping[str, Sequence[int]] | None = None,
) -> UnifiedKVRequestHandoff:
    """Build one connector-neutral request handoff.

    ``partial_warm_pages``, when given, supplies already-finalized partial
    warm sets and ``candidates`` is not consulted.
    """
    layer_names = set(layer_policies)
    if set(logical_page_count_by_layer) != layer_names:
        raise ValueError("logical_page_count_by_layer must cover every layer.")
    if set(storage_page_size_by_layer) != layer_names:
        raise ValueError("storage_page_size_by_layer must cover every layer.")
    if not set(candidates).issubset(layer_names):
        raise ValueError("Warm candidates contain an unknown layer.")

    if partial_warm_pages is not None:
        if not set(partial_warm_pages).issubset(layer_names):
            raise ValueError("Warm pages contain an unknown layer.")
        selected_partial_pages = {
            layer_name: list(pages) for layer_name, pages in partial_warm_pages.items()
        }
    else:
        selected_partial_pages = select_warm_pages_by_layer(
            candidates,
            {
                layer_name: policy
                for layer_name, policy in layer_policies.items()
                if layer_name in candidates
            },
        )
    warm_pages_by_layer: dict[str, list[int]] = {}
    transfer_mode_by_layer: dict[str, str] = {}
    owners: dict[str, str | None] = {}
    for layer_name, policy in layer_policies.items():
        transfer_mode_by_layer[layer_name] = policy.transfer_mode
        num_pages = logical_page_count_by_layer[layer_name]
        if policy.transfer_mode == "full":
            warm_pages_by_layer[layer_name] = list(range(num_pages))
            owners[layer_name] = None
        else:
            warm_pages_by_layer[layer_name] = selected_partial_pages.get(
                layer_name,
                list(range(num_pages)),
            )
            owners[layer_name] = (
                remote_owner_by_layer.get(layer_name)
                if remote_owner_by_layer is not None
                else None
            )

    return UnifiedKVRequestHandoff(
        request_id=request_id,
        warm_pages_by_layer=warm_pages_by_layer,
        logical_page_count_by_layer=dict(logical_page_count_by_layer),
        storage_page_size_by_layer=dict(storage_page_size_by_layer),
        remote_owner_by_layer=owners,
        transfer_mode_by_layer=transfer_mode_by_layer,
        request_generation=request_generation,
        handoff_epoch=handoff_epoch,
    )
