# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serializable per-layer Unified KV producer/consumer metadata."""

from __future__ import annotations

import array
import base64
import os
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import msgspec
import numpy as np

from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageCandidate
from vllm.v1.unified_kv.warm_pages import select_warm_pages_by_layer

UNIFIED_KV_HANDOFF_PARAM = "unified_kv_handoff"
_COMPACT_HANDOFF_WIRE = (
    os.environ.get("UNIFIED_KV_COMPACT_HANDOFF_WIRE", "1") != "0"
)
_UKV_HANDOFF_B64_KEY = "_ukv_handoff_b64"
_UKV_RBI_B64_KEY = "_ukv_rbi_b64"
_VECTORIZE_THRESHOLD = 32


def vectorize_warm_meta_enabled() -> bool:
    return (
        os.environ.get("UNIFIED_KV_PACK_IPC_ARRAYS", "1") != "0"
        and os.environ.get("UNIFIED_KV_VECTORIZE_WARM_META", "1") != "0"
    )


_RO_ARANGE_I32_CACHE: OrderedDict[int, np.ndarray] = OrderedDict()
_RO_ARANGE_I32_CACHE_MAX = 64


def get_ro_arange_int32(num_pages: int) -> np.ndarray:
    arr = _RO_ARANGE_I32_CACHE.get(num_pages)
    if arr is not None:
        _RO_ARANGE_I32_CACHE.move_to_end(num_pages)
        return arr
    arr = np.arange(num_pages, dtype=np.int32)
    arr.setflags(write=False)
    _RO_ARANGE_I32_CACHE[num_pages] = arr
    if len(_RO_ARANGE_I32_CACHE) > _RO_ARANGE_I32_CACHE_MAX:
        _RO_ARANGE_I32_CACHE.popitem(last=False)
    return arr


_HANDOFF_WARM_NP_CACHE: OrderedDict[
    int, tuple[UnifiedKVRequestHandoff, dict[str, np.ndarray]]
] = OrderedDict()


def get_handoff_warm_pages_np(
    handoff: UnifiedKVRequestHandoff,
) -> dict[str, np.ndarray] | None:
    entry = _HANDOFF_WARM_NP_CACHE.get(id(handoff))
    if entry is not None and entry[0] is handoff:
        _HANDOFF_WARM_NP_CACHE.move_to_end(id(handoff))
        return entry[1]
    return None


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


_HANDOFF_DECODE_CACHE: OrderedDict[int, tuple[object, UnifiedKVRequestHandoff]] = (
    OrderedDict()
)
_HANDOFF_DECODE_CACHE_MAX = 256


def pack_remote_block_ids(block_ids: Sequence[Sequence[int]]) -> Any:
    """Compactly encode remote_block_ids for HTTP/JSON P->D handoff."""
    if not _COMPACT_HANDOFF_WIRE or not block_ids:
        return block_ids
    uniq_lists: list[Sequence[int]] = []
    uniq_bytes: list[bytes] = []
    group_idx: list[int] = []
    for g in block_ids:
        found = -1
        for ui, ul in enumerate(uniq_lists):
            if g is ul or g == ul:
                found = ui
                break
        if found < 0:
            found = len(uniq_lists)
            uniq_lists.append(g)
            uniq_bytes.append(array.array("i", g).tobytes())
        group_idx.append(found)
    blob = zlib.compress(
        msgspec.msgpack.encode((group_idx, uniq_bytes)), level=1
    )
    return {_UKV_RBI_B64_KEY: base64.b64encode(blob).decode("ascii")}


_RBI_DECODE_CACHE: OrderedDict[
    tuple[int, bool], tuple[object, tuple[Any, ...]]
] = OrderedDict()


def unpack_remote_block_ids(value: Any) -> Any:
    """Decode compact or plain remote_block_ids into a sequence of sequences."""
    if isinstance(value, Mapping) and _UKV_RBI_B64_KEY in value:
        vec = vectorize_warm_meta_enabled()
        key = (id(value), vec)
        cached = _RBI_DECODE_CACHE.get(key)
        if cached is not None and cached[0] is value:
            _RBI_DECODE_CACHE.move_to_end(key)
            return cached[1]
        raw = zlib.decompress(base64.b64decode(value[_UKV_RBI_B64_KEY]))
        group_idx, uniq_bytes = msgspec.msgpack.decode(raw)
        if vec:
            uniq_seqs: list[Any] = [
                np.frombuffer(b, dtype=np.int32)
                if len(b) >= _VECTORIZE_THRESHOLD * 4
                else tuple(array.array("i", b).tolist())
                for b in uniq_bytes
            ]
        else:
            uniq_seqs = [
                tuple(array.array("i", b).tolist()) for b in uniq_bytes
            ]
        decoded = tuple(uniq_seqs[i] for i in group_idx)
        _RBI_DECODE_CACHE[key] = (value, decoded)
        if len(_RBI_DECODE_CACHE) > _HANDOFF_DECODE_CACHE_MAX:
            _RBI_DECODE_CACHE.popitem(last=False)
        return decoded
    return value


def _pack_handoff_wire(handoff: UnifiedKVRequestHandoff) -> dict[str, Any]:
    """Compactly encode UnifiedKVRequestHandoff, omitting full range lists."""
    uniq_lists: list[list[int]] = []
    uniq_bytes: list[bytes] = []
    layer_idx: dict[str, int] = {}
    for lname, pages in handoff.warm_pages_by_layer.items():
        if (
            handoff.transfer_mode_by_layer.get(lname) == "full"
            and len(pages) == handoff.logical_page_count_by_layer.get(lname, -1)
            and (not pages or (pages[0] == 0 and pages[-1] == len(pages) - 1))
        ):
            # Reconstructed on consumer as shared list(range(num_pages)).
            continue
        found = -1
        for ui, ul in enumerate(uniq_lists):
            if pages is ul or pages == ul:
                found = ui
                break
        if found < 0:
            found = len(uniq_lists)
            uniq_lists.append(pages)
            uniq_bytes.append(array.array("i", pages).tobytes())
        layer_idx[lname] = found
    payload = (
        handoff.request_id,
        handoff.logical_page_count_by_layer,
        handoff.storage_page_size_by_layer,
        handoff.remote_owner_by_layer,
        handoff.transfer_mode_by_layer,
        int(handoff.request_generation),
        int(handoff.handoff_epoch),
        layer_idx,
        uniq_bytes,
    )
    blob = zlib.compress(msgspec.msgpack.encode(payload), level=1)
    return {
        _UKV_HANDOFF_B64_KEY: base64.b64encode(blob).decode("ascii"),
        "handoff_epoch": int(handoff.handoff_epoch),
    }


def _unpack_handoff_wire(b64_str: str) -> UnifiedKVRequestHandoff:
    raw = zlib.decompress(base64.b64decode(b64_str))
    (
        request_id,
        logical_page_count_by_layer,
        storage_page_size_by_layer,
        remote_owner_by_layer,
        transfer_mode_by_layer,
        request_generation,
        handoff_epoch,
        layer_idx,
        uniq_bytes,
    ) = msgspec.msgpack.decode(raw)
    uniq_arrs = [np.frombuffer(b, dtype=np.int32) for b in uniq_bytes]
    uniq_lists = [a.tolist() for a in uniq_arrs]
    full_range_cache: dict[int, list[int]] = {}
    warm_pages_by_layer: dict[str, list[int]] = {}
    warm_pages_np: dict[str, np.ndarray] = {}
    for lname, num_pages in logical_page_count_by_layer.items():
        if lname in layer_idx:
            u_idx = layer_idx[lname]
            warm_pages_by_layer[lname] = uniq_lists[u_idx]
            warm_pages_np[lname] = uniq_arrs[u_idx]
        else:
            r_list = full_range_cache.get(num_pages)
            if r_list is None:
                r_list = list(range(num_pages))
                full_range_cache[num_pages] = r_list
            warm_pages_by_layer[lname] = r_list
            warm_pages_np[lname] = get_ro_arange_int32(int(num_pages))
    handoff = UnifiedKVRequestHandoff(
        request_id=request_id,
        warm_pages_by_layer=warm_pages_by_layer,
        logical_page_count_by_layer=logical_page_count_by_layer,
        storage_page_size_by_layer=storage_page_size_by_layer,
        remote_owner_by_layer=remote_owner_by_layer,
        transfer_mode_by_layer=transfer_mode_by_layer,
        request_generation=int(request_generation),
        handoff_epoch=int(handoff_epoch),
    )
    _HANDOFF_WARM_NP_CACHE[id(handoff)] = (handoff, warm_pages_np)
    if len(_HANDOFF_WARM_NP_CACHE) > _HANDOFF_DECODE_CACHE_MAX:
        _HANDOFF_WARM_NP_CACHE.popitem(last=False)
    return handoff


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
        if _UKV_HANDOFF_B64_KEY in value:
            decoded = _unpack_handoff_wire(str(value[_UKV_HANDOFF_B64_KEY]))
        else:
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
    if _COMPACT_HANDOFF_WIRE:
        result[UNIFIED_KV_HANDOFF_PARAM] = _pack_handoff_wire(handoff)
    else:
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
    full_range_cache: dict[int, list[int]] = {}
    for layer_name, policy in layer_policies.items():
        transfer_mode_by_layer[layer_name] = policy.transfer_mode
        num_pages = logical_page_count_by_layer[layer_name]
        if policy.transfer_mode == "full":
            r_list = full_range_cache.get(num_pages)
            if r_list is None:
                r_list = list(range(num_pages))
                full_range_cache[num_pages] = r_list
            warm_pages_by_layer[layer_name] = r_list
            owners[layer_name] = None
        else:
            r_fallback = selected_partial_pages.get(layer_name)
            if r_fallback is None:
                r_fallback = full_range_cache.get(num_pages)
                if r_fallback is None:
                    r_fallback = list(range(num_pages))
                    full_range_cache[num_pages] = r_fallback
            warm_pages_by_layer[layer_name] = r_fallback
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
