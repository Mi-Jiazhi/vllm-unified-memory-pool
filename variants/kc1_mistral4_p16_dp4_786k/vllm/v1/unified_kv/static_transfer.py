# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Backend-neutral static warm-page transfer planning and packing."""

from __future__ import annotations

import array
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def _as_ro_int32(seq: Sequence[int] | np.ndarray) -> np.ndarray:
    if (
        isinstance(seq, np.ndarray)
        and seq.dtype == np.int32
        and seq.flags.c_contiguous
    ):
        if seq.flags.writeable:
            arr = seq.copy()
            arr.setflags(write=False)
            return arr
        return seq
    arr = np.asarray(seq, dtype=np.int32)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.int32)
    if arr.flags.writeable:
        arr.setflags(write=False)
    return arr


def _to_int32_bytes(seq: Sequence[int] | np.ndarray) -> bytes:
    if (
        isinstance(seq, np.ndarray)
        and seq.dtype == np.int32
        and seq.flags.c_contiguous
    ):
        return seq.tobytes()
    return array.array("i", seq).tobytes()


@dataclass(frozen=True, kw_only=True)
class StaticWarmTransferSpec:
    """One logical transfer operation for one layer namespace."""

    request_id: str
    layer_name: str
    namespace_id: int
    logical_page_ids: tuple[int, ...] | np.ndarray
    source_block_ids: tuple[int, ...] | np.ndarray
    target_block_ids: tuple[int, ...] | np.ndarray
    storage_page_size: int
    transfer_mode: str

    @classmethod
    def _unchecked(
        cls,
        *,
        request_id: str,
        layer_name: str,
        namespace_id: int,
        logical_page_ids: tuple[int, ...] | np.ndarray,
        source_block_ids: tuple[int, ...] | np.ndarray,
        target_block_ids: tuple[int, ...] | np.ndarray,
        storage_page_size: int,
        transfer_mode: str,
    ) -> StaticWarmTransferSpec:
        obj = object.__new__(cls)
        object.__setattr__(obj, "request_id", request_id)
        object.__setattr__(obj, "layer_name", layer_name)
        object.__setattr__(obj, "namespace_id", namespace_id)
        object.__setattr__(obj, "logical_page_ids", logical_page_ids)
        object.__setattr__(obj, "source_block_ids", source_block_ids)
        object.__setattr__(obj, "target_block_ids", target_block_ids)
        object.__setattr__(obj, "storage_page_size", storage_page_size)
        object.__setattr__(obj, "transfer_mode", transfer_mode)
        return obj

    def __getstate__(self) -> tuple:
        if (
            len(self.logical_page_ids) >= 32
            and os.environ.get("UNIFIED_KV_PACK_IPC_ARRAYS", "1") != "0"
        ):
            vec = os.environ.get("UNIFIED_KV_VECTORIZE_WARM_META", "1") != "0"
            if vec:
                n = len(self.logical_page_ids)
                l_payload: bytes | tuple[str, int]
                if (
                    self.transfer_mode == "full"
                    and int(self.logical_page_ids[0]) == 0
                    and int(self.logical_page_ids[-1]) == n - 1
                ):
                    l_payload = ("arange", n)
                else:
                    l_payload = _to_int32_bytes(self.logical_page_ids)
                return (
                    2,
                    self.request_id,
                    self.layer_name,
                    self.namespace_id,
                    l_payload,
                    _to_int32_bytes(self.source_block_ids),
                    _to_int32_bytes(self.target_block_ids),
                    self.storage_page_size,
                    self.transfer_mode,
                )
            return (
                True,
                self.request_id,
                self.layer_name,
                self.namespace_id,
                _to_int32_bytes(self.logical_page_ids),
                _to_int32_bytes(self.source_block_ids),
                _to_int32_bytes(self.target_block_ids),
                self.storage_page_size,
                self.transfer_mode,
            )
        return (
            False,
            self.request_id,
            self.layer_name,
            self.namespace_id,
            self.logical_page_ids,
            self.source_block_ids,
            self.target_block_ids,
            self.storage_page_size,
            self.transfer_mode,
        )

    def __setstate__(self, state: tuple) -> None:
        packed, req_id, lname, ns_id, l_ids, s_ids, t_ids, psize, mode = state
        if packed == 2:
            if isinstance(l_ids, tuple) and len(l_ids) == 2 and l_ids[0] == "arange":
                from vllm.v1.unified_kv.handoff import get_ro_arange_int32

                l_ids = get_ro_arange_int32(int(l_ids[1]))
            else:
                l_ids = np.frombuffer(l_ids, dtype=np.int32)
            s_ids = np.frombuffer(s_ids, dtype=np.int32)
            t_ids = np.frombuffer(t_ids, dtype=np.int32)
        elif packed:
            l_ids = tuple(np.frombuffer(l_ids, dtype=np.int32).tolist())
            s_ids = tuple(np.frombuffer(s_ids, dtype=np.int32).tolist())
            t_ids = tuple(np.frombuffer(t_ids, dtype=np.int32).tolist())
        object.__setattr__(self, "request_id", req_id)
        object.__setattr__(self, "layer_name", lname)
        object.__setattr__(self, "namespace_id", ns_id)
        object.__setattr__(self, "logical_page_ids", l_ids)
        object.__setattr__(self, "source_block_ids", s_ids)
        object.__setattr__(self, "target_block_ids", t_ids)
        object.__setattr__(self, "storage_page_size", psize)
        object.__setattr__(self, "transfer_mode", mode)

    def __post_init__(self) -> None:
        count = len(self.logical_page_ids)
        if len(self.source_block_ids) != count:
            raise ValueError("source_block_ids must match logical_page_ids.")
        if len(self.target_block_ids) != count:
            raise ValueError("target_block_ids must match logical_page_ids.")
        if self.storage_page_size <= 0:
            raise ValueError("storage_page_size must be positive.")
        if count > 0:
            if isinstance(self.logical_page_ids, np.ndarray):
                if int(self.logical_page_ids.min()) < 0:
                    raise ValueError("logical_page_ids must be non-negative.")
                if np.unique(self.logical_page_ids).size != count:
                    raise ValueError("logical_page_ids must be unique.")
            else:
                if min(self.logical_page_ids) < 0:
                    raise ValueError("logical_page_ids must be non-negative.")
                if len(set(self.logical_page_ids)) != count:
                    raise ValueError("logical_page_ids must be unique.")
            if isinstance(self.source_block_ids, np.ndarray):
                if int(self.source_block_ids.min()) < 0:
                    raise ValueError("source_block_ids must be physical block ids.")
            elif min(self.source_block_ids) < 0:
                raise ValueError("source_block_ids must be physical block ids.")
            if isinstance(self.target_block_ids, np.ndarray):
                if int(self.target_block_ids.min()) < 0:
                    raise ValueError("target_block_ids must be physical block ids.")
            elif min(self.target_block_ids) < 0:
                raise ValueError("target_block_ids must be physical block ids.")


@dataclass(frozen=True, kw_only=True)
class PackedStaticWarmTransfer:
    """Packed tensors for one layer-level logical transfer operation."""

    spec: StaticWarmTransferSpec
    components: Mapping[str, torch.Tensor]

    @property
    def payload_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.components.values()
        )


@dataclass(frozen=True, kw_only=True)
class StaticWarmGroupTransferPlan:
    """Connector group block lists plus layer-qualified logical operations."""

    local_block_ids: tuple[list[int], ...]
    remote_block_ids: tuple[list[int], ...]
    transfers: tuple[StaticWarmTransferSpec, ...]


class StaticWarmTransferBackend(Protocol):
    """Minimal backend contract: one call transfers one layer page batch."""

    def transfer_layer_batch(
        self,
        transfer: PackedStaticWarmTransfer,
    ) -> None: ...


def _validate_layer_handoff(
    handoff: UnifiedKVRequestHandoff,
    layer_name: str,
) -> tuple[tuple[int, ...], int, str]:
    required_maps = (
        handoff.warm_pages_by_layer,
        handoff.logical_page_count_by_layer,
        handoff.storage_page_size_by_layer,
        handoff.transfer_mode_by_layer,
    )
    if any(layer_name not in mapping for mapping in required_maps):
        raise ValueError(f"Unified KV handoff is missing layer {layer_name!r}.")

    logical_page_count = handoff.logical_page_count_by_layer[layer_name]
    raw_pages = handoff.warm_pages_by_layer[layer_name]
    logical_page_ids = raw_pages if type(raw_pages) is tuple else tuple(raw_pages)
    if len(logical_page_ids) >= 64:
        p_arr = np.asarray(logical_page_ids, dtype=np.int64)
        if bool((p_arr[1:] <= p_arr[:-1]).any()):
            raise ValueError(
                f"Warm pages for {layer_name!r} must be unique and sorted."
            )
    elif len(logical_page_ids) > 1 and any(
        a >= b for a, b in pairwise(logical_page_ids)
    ):
        raise ValueError(f"Warm pages for {layer_name!r} must be unique and sorted.")
    if logical_page_ids and (
        logical_page_ids[0] < 0 or logical_page_ids[-1] >= logical_page_count
    ):
        raise ValueError(
            f"Warm pages for {layer_name!r} exceed its logical page range."
        )
    transfer_mode = handoff.transfer_mode_by_layer[layer_name]
    if transfer_mode not in ("full", "partial", "window"):
        raise ValueError(
            f"Invalid transfer mode {transfer_mode!r} for layer {layer_name!r}."
        )
    if transfer_mode == "full" and len(logical_page_ids) != logical_page_count:
        raise ValueError(f"Full-transfer layer {layer_name!r} must include every page.")
    storage_page_size = handoff.storage_page_size_by_layer[layer_name]
    if storage_page_size <= 0:
        raise ValueError("storage_page_size must be positive.")
    return (
        logical_page_ids,
        storage_page_size,
        transfer_mode,
    )


def build_static_warm_transfer_spec(
    *,
    handoff: UnifiedKVRequestHandoff,
    layer_name: str,
    namespace_id: int,
    source_blocks_by_logical_page: Mapping[int, int],
    target_blocks_by_logical_page: Mapping[int, int],
) -> StaticWarmTransferSpec:
    """Build one ordered layer/page batch from producer and consumer tables."""
    logical_page_ids, storage_page_size, transfer_mode = _validate_layer_handoff(
        handoff,
        layer_name,
    )
    try:
        source_block_ids = tuple(
            source_blocks_by_logical_page[page_id] for page_id in logical_page_ids
        )
        target_block_ids = tuple(
            target_blocks_by_logical_page[page_id] for page_id in logical_page_ids
        )
    except KeyError as exc:
        raise ValueError(
            f"Missing physical block for {layer_name!r} logical page {exc.args[0]}."
        ) from exc

    return StaticWarmTransferSpec(
        request_id=handoff.request_id,
        layer_name=layer_name,
        namespace_id=namespace_id,
        logical_page_ids=logical_page_ids,
        source_block_ids=source_block_ids,
        target_block_ids=target_block_ids,
        storage_page_size=storage_page_size,
        transfer_mode=transfer_mode,
    )


def _validate_layer_handoff_np(
    handoff: UnifiedKVRequestHandoff,
    layer_name: str,
    warm_np_map: dict[str, np.ndarray] | None,
    validated_cache: dict[int, np.ndarray],
) -> tuple[np.ndarray, int, str]:
    required_maps = (
        handoff.warm_pages_by_layer,
        handoff.logical_page_count_by_layer,
        handoff.storage_page_size_by_layer,
        handoff.transfer_mode_by_layer,
    )
    if any(layer_name not in mapping for mapping in required_maps):
        raise ValueError(f"Unified KV handoff is missing layer {layer_name!r}.")

    logical_page_count = handoff.logical_page_count_by_layer[layer_name]
    raw_pages = handoff.warm_pages_by_layer[layer_name]
    raw_id = id(raw_pages)
    p_arr = validated_cache.get(raw_id)
    if p_arr is None:
        if warm_np_map is not None and layer_name in warm_np_map:
            p_arr = warm_np_map[layer_name]
        else:
            p_arr = _as_ro_int32(raw_pages)
        if p_arr.size > 1 and bool((p_arr[1:] <= p_arr[:-1]).any()):
            raise ValueError(
                f"Warm pages for {layer_name!r} must be unique and sorted."
            )
        validated_cache[raw_id] = p_arr
    if p_arr.size > 0 and (
        int(p_arr[0]) < 0 or int(p_arr[-1]) >= logical_page_count
    ):
        raise ValueError(
            f"Warm pages for {layer_name!r} exceed its logical page range."
        )
    transfer_mode = handoff.transfer_mode_by_layer[layer_name]
    if transfer_mode not in ("full", "partial", "window"):
        raise ValueError(
            f"Invalid transfer mode {transfer_mode!r} for layer {layer_name!r}."
        )
    if transfer_mode == "full" and p_arr.size != logical_page_count:
        raise ValueError(f"Full-transfer layer {layer_name!r} must include every page.")
    storage_page_size = handoff.storage_page_size_by_layer[layer_name]
    if storage_page_size <= 0:
        raise ValueError("storage_page_size must be positive.")
    return (
        p_arr,
        storage_page_size,
        transfer_mode,
    )


def build_static_warm_group_transfer_plan(
    *,
    handoff: UnifiedKVRequestHandoff,
    kv_cache_config: KVCacheConfig,
    local_block_ids: Sequence[Sequence[int]],
    remote_block_ids: Sequence[Sequence[int]],
) -> StaticWarmGroupTransferPlan:
    """Filter connector block lists while preserving layer/page identity.

    Partial groups are required to be per-layer. Full-transfer groups may
    contain multiple layers because they share one complete logical table.
    """
    from vllm.v1.unified_kv.handoff import (
        get_handoff_warm_pages_np,
        vectorize_warm_meta_enabled,
    )

    groups = kv_cache_config.kv_cache_groups
    if len(local_block_ids) != len(groups) or len(remote_block_ids) != len(groups):
        raise ValueError("Connector block groups must match KV cache groups.")

    use_vec = vectorize_warm_meta_enabled() and any(
        isinstance(g, np.ndarray) or len(g) >= 32 for g in local_block_ids
    )
    if use_vec:
        warm_np_map = get_handoff_warm_pages_np(handoff)
        validated_cache: dict[int, np.ndarray] = {}
        filtered_local_np: list[np.ndarray] = []
        filtered_remote_np: list[np.ndarray] = []
        transfers_vec: list[StaticWarmTransferSpec] = []
        for namespace_id, (group, local_ids, remote_ids) in enumerate(
            zip(groups, local_block_ids, remote_block_ids, strict=True)
        ):
            if not group.layer_names:
                raise ValueError(f"KV cache group {namespace_id} has no layers.")
            representative = group.layer_names[0]
            p_arr, storage_page_size, transfer_mode = _validate_layer_handoff_np(
                handoff,
                representative,
                warm_np_map,
                validated_cache,
            )
            first_raw = handoff.warm_pages_by_layer[representative]
            rep_lpc = handoff.logical_page_count_by_layer[representative]
            for layer_name in group.layer_names[1:]:
                if transfer_mode == "partial":
                    raise ValueError(
                        "Partial Unified KV groups must contain exactly one layer; "
                        "multi-layer full/window groups must agree on transferred pages."
                    )
                other_raw = handoff.warm_pages_by_layer.get(layer_name)
                if (
                    other_raw is first_raw
                    and handoff.transfer_mode_by_layer.get(layer_name) == transfer_mode
                    and handoff.logical_page_count_by_layer.get(layer_name) == rep_lpc
                    and handoff.storage_page_size_by_layer.get(layer_name)
                    == storage_page_size
                ):
                    continue
                other_arr, _, other_mode = _validate_layer_handoff_np(
                    handoff,
                    layer_name,
                    warm_np_map,
                    validated_cache,
                )
                if other_mode != transfer_mode or not np.array_equal(other_arr, p_arr):
                    raise ValueError(
                        "Partial Unified KV groups must contain exactly one layer; "
                        "multi-layer full/window groups must agree on transferred pages."
                    )

            if len(remote_ids) < rep_lpc:
                raise ValueError(
                    f"Remote group {namespace_id} has {len(remote_ids)} blocks for "
                    f"{rep_lpc} logical pages."
                )
            if len(local_ids) != p_arr.size:
                raise ValueError(
                    f"Local group {namespace_id} has {len(local_ids)} blocks for "
                    f"{p_arr.size} transferred pages."
                )

            remote_arr = _as_ro_int32(remote_ids)
            if transfer_mode == "full":
                selected_remote = remote_arr[:rep_lpc]
            else:
                selected_remote = remote_arr[p_arr]
                selected_remote.setflags(write=False)
            local_arr = _as_ro_int32(local_ids)
            if selected_remote.size > 0 and int(selected_remote.min()) < 0:
                raise ValueError("source_block_ids must be physical block ids.")
            if local_arr.size > 0 and int(local_arr.min()) < 0:
                raise ValueError("target_block_ids must be physical block ids.")
            filtered_local_np.append(local_arr)
            filtered_remote_np.append(selected_remote)
            transfers_vec.append(
                StaticWarmTransferSpec._unchecked(
                    request_id=handoff.request_id,
                    layer_name=representative,
                    namespace_id=namespace_id,
                    logical_page_ids=p_arr,
                    source_block_ids=selected_remote,
                    target_block_ids=local_arr,
                    storage_page_size=storage_page_size,
                    transfer_mode=transfer_mode,
                )
            )
        return StaticWarmGroupTransferPlan(
            local_block_ids=tuple(filtered_local_np),  # type: ignore[arg-type]
            remote_block_ids=tuple(filtered_remote_np),  # type: ignore[arg-type]
            transfers=tuple(transfers_vec),
        )

    filtered_local: list[list[int]] = []
    filtered_remote: list[list[int]] = []
    transfers: list[StaticWarmTransferSpec] = []
    for namespace_id, (group, local_ids, remote_ids) in enumerate(
        zip(groups, local_block_ids, remote_block_ids, strict=True)
    ):
        if not group.layer_names:
            raise ValueError(f"KV cache group {namespace_id} has no layers.")
        representative = group.layer_names[0]
        logical_page_ids, storage_page_size, transfer_mode = _validate_layer_handoff(
            handoff,
            representative,
        )
        first_raw = handoff.warm_pages_by_layer[representative]
        for layer_name in group.layer_names[1:]:
            if transfer_mode == "partial":
                raise ValueError(
                    "Partial Unified KV groups must contain exactly one layer; "
                    "multi-layer full/window groups must agree on transferred pages."
                )
            other_raw = handoff.warm_pages_by_layer.get(layer_name)
            if (
                other_raw is not None
                and handoff.transfer_mode_by_layer.get(layer_name) == transfer_mode
                and handoff.logical_page_count_by_layer.get(layer_name)
                == handoff.logical_page_count_by_layer[representative]
                and handoff.storage_page_size_by_layer.get(layer_name)
                == storage_page_size
                and (
                    other_raw is first_raw
                    or (
                        transfer_mode == "full"
                        and len(other_raw) == len(logical_page_ids)
                        and (
                            not other_raw
                            or (
                                other_raw[0] == 0
                                and other_raw[-1] == len(logical_page_ids) - 1
                                and (
                                    len(other_raw) == 1
                                    or (
                                        not bool(
                                            (
                                                (
                                                    o_arr := np.asarray(
                                                        other_raw, dtype=np.int64
                                                    )
                                                )[1:]
                                                <= o_arr[:-1]
                                            ).any()
                                        )
                                        if len(other_raw) >= 64
                                        else all(a < b for a, b in pairwise(other_raw))
                                    )
                                )
                            )
                        )
                    )
                    or tuple(other_raw) == logical_page_ids
                )
            ):
                continue
            other_ids, _, other_mode = _validate_layer_handoff(
                handoff,
                layer_name,
            )
            if other_mode != transfer_mode or other_ids != logical_page_ids:
                raise ValueError(
                    "Partial Unified KV groups must contain exactly one layer; "
                    "multi-layer full/window groups must agree on transferred pages."
                )

        logical_page_count = handoff.logical_page_count_by_layer[representative]
        if len(remote_ids) < logical_page_count:
            raise ValueError(
                f"Remote group {namespace_id} has {len(remote_ids)} blocks for "
                f"{logical_page_count} logical pages."
            )
        if len(local_ids) != len(logical_page_ids):
            raise ValueError(
                f"Local group {namespace_id} has {len(local_ids)} blocks for "
                f"{len(logical_page_ids)} transferred pages."
            )

        if transfer_mode == "full":
            selected_remote = list(remote_ids[:logical_page_count])
        else:
            selected_remote = [remote_ids[page_id] for page_id in logical_page_ids]
        local_list = list(local_ids) if type(local_ids) is not list else local_ids
        if selected_remote and min(selected_remote) < 0:
            raise ValueError("source_block_ids must be physical block ids.")
        if local_list and min(local_list) < 0:
            raise ValueError("target_block_ids must be physical block ids.")
        filtered_local.append(list(local_list))
        filtered_remote.append(selected_remote)
        transfers.append(
            StaticWarmTransferSpec._unchecked(
                request_id=handoff.request_id,
                layer_name=representative,
                namespace_id=namespace_id,
                logical_page_ids=logical_page_ids,
                source_block_ids=tuple(selected_remote),
                target_block_ids=tuple(local_list),
                storage_page_size=storage_page_size,
                transfer_mode=transfer_mode,
            )
        )

    return StaticWarmGroupTransferPlan(
        local_block_ids=tuple(filtered_local),
        remote_block_ids=tuple(filtered_remote),
        transfers=tuple(transfers),
    )


def pack_static_warm_transfer(
    spec: StaticWarmTransferSpec,
    components: Mapping[str, torch.Tensor],
) -> PackedStaticWarmTransfer:
    """Gather all data/scales for a layer into one page-batched payload."""
    if not components:
        raise ValueError("At least one page tensor component is required.")
    packed: dict[str, torch.Tensor] = {}
    for name, tensor in components.items():
        if tensor.ndim == 0:
            raise ValueError(f"Page tensor component {name!r} must have a block axis.")
        indices = torch.as_tensor(
            spec.source_block_ids,
            dtype=torch.long,
            device=tensor.device,
        )
        packed[name] = tensor.index_select(0, indices).contiguous()
    return PackedStaticWarmTransfer(spec=spec, components=packed)


def install_packed_static_warm_transfer(
    transfer: PackedStaticWarmTransfer,
    target_components: Mapping[str, torch.Tensor],
) -> None:
    """Scatter one packed layer batch into consumer physical blocks."""
    if set(target_components) != set(transfer.components):
        raise ValueError("Packed and target tensor components must match.")
    for name, packed in transfer.components.items():
        target = target_components[name]
        indices = torch.as_tensor(
            transfer.spec.target_block_ids,
            dtype=torch.long,
            device=target.device,
        )
        target.index_copy_(0, indices, packed.to(device=target.device))


def execute_static_warm_transfers(
    backend: StaticWarmTransferBackend,
    transfers: Sequence[PackedStaticWarmTransfer],
) -> None:
    """Submit exactly one backend operation per layer batch."""
    for transfer in transfers:
        backend.transfer_layer_batch(transfer)


@dataclass(frozen=True, kw_only=True)
class ProducerKVLease:
    """Pinned producer blocks for one request generation."""

    request_id: str
    generation: int
    blocks_by_layer: Mapping[str, tuple[int, ...]]
    deadline: float


class ProducerKVLifecycle:
    """Track producer pinning until decode completion, abort, or timeout."""

    def __init__(self, *, timeout_s: float = 480.0) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        self.timeout_s = timeout_s
        self._leases: dict[str, ProducerKVLease] = {}
        self._next_generation: dict[str, int] = {}

    def pin(
        self,
        request_id: str,
        blocks_by_layer: Mapping[str, Sequence[int]],
        *,
        now: float | None = None,
    ) -> ProducerKVLease:
        """Pin a new request generation, replacing only identical retries."""
        now = time.monotonic() if now is None else now
        normalized = {
            layer_name: tuple(block_ids)
            for layer_name, block_ids in blocks_by_layer.items()
        }
        active = self._leases.get(request_id)
        if active is not None and active.blocks_by_layer != normalized:
            raise ValueError(
                f"Request {request_id!r} is already pinned with different blocks."
            )
        generation = self._next_generation.get(request_id, 0) + 1
        self._next_generation[request_id] = generation
        lease = ProducerKVLease(
            request_id=request_id,
            generation=generation,
            blocks_by_layer=normalized,
            deadline=now + self.timeout_s,
        )
        self._leases[request_id] = lease
        return lease

    def get(self, request_id: str) -> ProducerKVLease | None:
        return self._leases.get(request_id)

    def complete(
        self,
        request_id: str,
        *,
        generation: int | None = None,
    ) -> ProducerKVLease | None:
        """Release a completed generation; stale notifications are ignored."""
        lease = self._leases.get(request_id)
        if lease is None:
            return None
        if generation is not None and generation != lease.generation:
            return None
        return self._leases.pop(request_id)

    def abort(
        self,
        request_id: str,
        *,
        generation: int | None = None,
    ) -> ProducerKVLease | None:
        """Treat an explicit consumer abort as a terminal completion."""
        return self.complete(request_id, generation=generation)

    def expire(self, *, now: float | None = None) -> list[ProducerKVLease]:
        """Release leases whose timeout backstop has elapsed."""
        now = time.monotonic() if now is None else now
        expired = [lease for lease in self._leases.values() if lease.deadline <= now]
        for lease in expired:
            self._leases.pop(lease.request_id, None)
        return expired
