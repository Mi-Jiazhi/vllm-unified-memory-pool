# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The transfer-thread scaffolding (KVTransferThread, KVCacheStoreSendingThread,
# KVCacheStoreRecvingThread) is adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Worker-side logic for MooncakeStoreConnector.

Includes the store worker, transfer threads, lookup server,
and MooncakeDistributedStore integration.
"""

import collections
import dataclasses
import json
import os
import queue
import socket
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import compress
from typing import Any, Literal, TypeVar

import regex as re
import torch
import zmq

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import rdma_utils
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    get_mooncake_dp_engine_index,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
    make_store_coordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (  # noqa: E501
    BlobBlockHashes,
    ChunkedTokenDatabase,
    KeyMetadata,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    PoolKey,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.protocol import (  # noqa: E501
    LOOKUP_MSG,
    RESET_MSG,
    RESP_ERR,
    RESP_OK,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_socket
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
from vllm.v1.unified_kv import ctrl_channel
from vllm.v1.unified_kv.export_gate import get_handoff_export_gate

from .metrics import MooncakeStoreConnectorStats

logger = init_logger(__name__)

# Test only (gate smoke): stall every handoff export this long after it
# claimed the gate and before it reads a page.
_INJECT_HANDOFF_PUT_DELAY_S = (
    float(os.environ.get("UKV_INJECT_HANDOFF_PUT_DELAY_MS", "0")) / 1000.0
)

DEFAULT_GLOBAL_SEGMENT_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB

MOONCAKE_NO_AVAILABLE_HANDLE = -200
DEFAULT_MAX_KEYS_PER_BATCH = 512
_T = TypeVar("_T")


def _rotate_list(values: list[_T], offset: int) -> list[_T]:
    return values[offset:] + values[:offset]


# Mirrors FileStorageConfig::local_buffer_size in Mooncake C++.
DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES = 1280 * 1024 * 1024

# Mirrors DirectIO alignment in Mooncake's AllocateBatch.
_DIRECT_IO_ALIGNMENT = 4096
_DIRECT_IO_PADDING_BYTES = 2 * _DIRECT_IO_ALIGNMENT

_STORE_COALESCE_PACKED_BLOCK = os.environ.get(
    "UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK", "0"
).strip().lower() in {"1", "true", "yes", "on"}
_COALESCED_PREFIX_GROUP_TAG = "cprefix"
_COALESCED_WINDOW_GROUP_TAG = "cwin"


def _coalesced_key_prefix(key_prefix: str, tag: str, block_size: int) -> str:
    head, sep, _ = key_prefix.rpartition("@group:")
    assert sep == "@group:", f"unexpected Mooncake key_prefix format: {key_prefix!r}"
    return f"{head}@group:{tag}{block_size}"


@dataclass(frozen=True)
class CoalescedGroupBundle:
    """Groups sharing a block size and reachability mask coalesced under 1 key/chunk."""

    bundle_id: int
    tag: str
    key_prefix: str
    block_size: int
    rep_group: int
    member_groups: tuple[int, ...]
    local_member_groups: tuple[int, ...]


def _build_coalesced_bundles(
    coord: MooncakeStoreCoordinator,
    token_dbs: Sequence[ChunkedTokenDatabase],
) -> tuple[tuple[CoalescedGroupBundle, ...], dict[int, CoalescedGroupBundle]]:
    """Group ``prefix_group_ids`` and identical-spec window groups by ``block_size``.

    Full-attention/C4A prefix groups all share identical full-prefix reachability,
    so any prefix groups with equal ``block_size`` coalesce into one bundle.
    Windowed groups coalesce only when their unwrapped ``KVCacheSpec`` is equal
    (identical ``block_size`` and ``sliding_window``), ensuring identical
    ``store_mask``, ``load_mask``, ``lookup_mask``, and ``SparsePageMask`` checkpoints.
    """
    prefix_set = set(coord.prefix_group_ids)
    by_bucket: dict[tuple[str, Any], list[int]] = defaultdict(list)
    for spec, group_ids, _ in coord.attention_groups:
        is_prefix = all(gid in prefix_set for gid in group_ids)
        if is_prefix:
            by_bucket[("prefix", spec.block_size)].extend(group_ids)
        else:
            by_bucket[("window", spec)].extend(group_ids)

    bundles: list[CoalescedGroupBundle] = []
    group_to_bundle: dict[int, CoalescedGroupBundle] = {}
    for (_, _), members in by_bucket.items():
        if len(members) <= 1:
            continue
        members_sorted = tuple(sorted(members))
        rep_group = members_sorted[0]
        block_size = token_dbs[rep_group].block_size
        tag = (
            f"{_COALESCED_PREFIX_GROUP_TAG}{len(bundles)}_"
            if rep_group in prefix_set
            else f"{_COALESCED_WINDOW_GROUP_TAG}{len(bundles)}_"
        )
        key_prefix = _coalesced_key_prefix(
            PoolKey.build_prefix(token_dbs[rep_group].metadata), tag, block_size
        )
        local_members = tuple(g for g in members_sorted if token_dbs[g].holds_layers)
        bundle = CoalescedGroupBundle(
            bundle_id=len(bundles),
            tag=tag,
            key_prefix=key_prefix,
            block_size=block_size,
            rep_group=rep_group,
            member_groups=members_sorted,
            local_member_groups=local_members,
        )
        bundles.append(bundle)
        for g in members_sorted:
            group_to_bundle[g] = bundle
    return tuple(bundles), group_to_bundle


def _prepare_coalesced_value(
    token_databases: Sequence[ChunkedTokenDatabase],
    member_groups: Sequence[int],
    start: int,
    end: int,
    block_ids_per_group: Sequence[list[int] | dict[int, int]],
) -> tuple[list[int], list[int], int]:
    """Build scatter-gather ``(addrs, sizes, rep_block_id)`` across ``member_groups``.

    Merges adjacent slices whose runtime physical addresses are contiguous to
    minimize RDMA/TCP scatter-gather entries per composite key.
    """
    raw_addrs: list[int] = []
    raw_sizes: list[int] = []
    rep_block_id = 0
    has_rep = False
    for g_idx in member_groups:
        db = token_databases[g_idx]
        if not db.holds_layers:
            continue
        addr, size, bid = db.prepare_value(start, end, block_ids_per_group[g_idx])  # type: ignore[arg-type]
        if not has_rep:
            rep_block_id = bid
            has_rep = True
        raw_addrs.extend(addr)
        raw_sizes.extend(size)

    if len(raw_addrs) <= 1:
        return raw_addrs, raw_sizes, rep_block_id

    merged_addrs: list[int] = [raw_addrs[0]]
    merged_sizes: list[int] = [raw_addrs[0] * 0 + raw_sizes[0]]
    for addr, size in zip(raw_addrs[1:], raw_sizes[1:], strict=True):
        if merged_addrs[-1] + merged_sizes[-1] == addr:
            merged_sizes[-1] += size
        else:
            merged_addrs.append(addr)
            merged_sizes.append(size)
    return merged_addrs, merged_sizes, rep_block_id


class _C4AExportHostSlab:
    """Pre-registered pinned host slot pool for pre-swap C4A handoff exports.

    Each slot holds ``slot_bytes`` contiguous bytes (one 64-token chunk across
    all local C4A layers on this pipeline stage). Staging pre-swap C4A chunks
    into this slab on the same CUDA stream before ``swap_packed_slots`` runs
    lets Mooncake Store export homogeneous coalesced ``cprefix`` keys while
    GPU memory immediately transitions to the permuted layout for NIXL /
    warm_release.
    """

    def __init__(self, slot_bytes: int, total_budget_bytes: int) -> None:
        self.slot_bytes = int(slot_bytes)
        num_slots = max(16, int(total_budget_bytes) // self.slot_bytes)
        self.num_slots = num_slots
        pin = torch.cuda.is_available()
        if pin:
            try:
                buf = torch.empty(
                    (num_slots, self.slot_bytes), dtype=torch.uint8, pin_memory=True
                )
            except RuntimeError:
                buf = torch.empty((num_slots, self.slot_bytes), dtype=torch.uint8)
        else:
            buf = torch.empty((num_slots, self.slot_bytes), dtype=torch.uint8)
        self.buffer = buf
        self.base_ptr = int(buf.data_ptr())
        self.total_bytes = int(buf.numel())
        self.cols_cache: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._free: collections.deque[int] = collections.deque(range(num_slots))
        self._held: dict[str, list[int]] = {}
        self._cond = threading.Condition()

    def slot_ptr(self, slot_idx: int) -> int:
        return self.base_ptr + slot_idx * self.slot_bytes

    def acquire(self, export_id: str, count: int) -> list[int]:
        if count <= 0:
            return []
        if count > self.num_slots:
            raise BufferError(
                f"C4A export {export_id} needs {count} slots > pool {self.num_slots}"
            )
        with self._cond:
            while len(self._free) < count:
                self._cond.wait()
            slots = [self._free.popleft() for _ in range(count)]
            self._held.setdefault(export_id, []).extend(slots)
            return slots

    def release(self, export_id: str) -> None:
        with self._cond:
            slots = self._held.pop(export_id, None)
            if slots:
                self._free.extend(slots)
                self._cond.notify_all()


MooncakeMode = Literal["embedded", "standalone-store"]


@dataclass
class MooncakeStoreConfig:
    """Configuration for MooncakeDistributedStore.

    ``mode`` selects the topology: ``embedded`` (each rank contributes
    ``global_segment_size`` in-process) or ``standalone-store`` (rank
    contributes 0; an external ``mooncake_client`` process owns the pool
    and the SSD tier).
    """

    metadata_server: str
    master_server_address: str
    protocol: str
    device_name: str
    mode: MooncakeMode = "embedded"
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    enable_offload: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("embedded", "standalone-store"):
            raise ValueError(f"unknown Mooncake mode: {self.mode!r}")
        if self.local_buffer_size <= 0:
            raise ValueError("local_buffer_size must be > 0")
        if self.mode == "embedded" and self.global_segment_size == 0:
            raise ValueError("embedded mode requires global_segment_size > 0")
        if self.mode == "standalone-store" and self.global_segment_size != 0:
            raise ValueError("standalone-store mode requires global_segment_size == 0")

    @staticmethod
    def from_file(file_path: str) -> "MooncakeStoreConfig":
        with open(file_path) as file:
            config = json.load(file)
        return MooncakeStoreConfig(
            metadata_server=config.get("metadata_server", ""),
            master_server_address=config.get("master_server_address", ""),
            protocol=config.get("protocol", "rdma"),
            device_name=config.get("device_name", ""),
            mode=config.get("mode", "embedded"),
            global_segment_size=_parse_size(
                config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE)
            ),
            local_buffer_size=_parse_size(
                config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            enable_offload=bool(config.get("enable_offload", False)),
        )

    @staticmethod
    def load_from_config() -> "MooncakeStoreConfig":
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError(
                "The environment variable 'MOONCAKE_CONFIG_PATH' is not set."
            )
        return MooncakeStoreConfig.from_file(config_path)


def _parse_size(value: Any) -> int:
    """Parse storage size strings with units: GB, MB, KB, B."""
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Unsupported type for size: {type(value)}") from e

    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("Size cannot be empty.")

    unit_multipliers = {
        "gb": 1024**3,
        "mb": 1024**2,
        "kb": 1024,
        "b": 1,
    }
    match = re.match(r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$", cleaned)
    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    unit = match.group(2) or "b"
    multiplier = unit_multipliers[unit]

    try:
        numeric_value = float(number_str)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value '{number_str}' in: '{value}'") from exc
    return int(numeric_value * multiplier)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _estimate_disk_offload_staging_bytes(size_list: list[int]) -> int:
    data_size = sum(size_list)
    return _align_up(data_size, _DIRECT_IO_ALIGNMENT) + _DIRECT_IO_PADDING_BYTES


def _sum_batch_bytes(sizes: list[list[int]]) -> int:
    return sum(sum(size) for size in sizes)


def _get_usable_disk_offload_buffer_budget_bytes(raw_budget_bytes: int) -> int:
    return max(1, int(raw_budget_bytes * envs.VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO))


def _split_disk_offload_load_batches(
    keys: list[str],
    addrs: list[list[int]],
    sizes: list[list[int]],
    usable_budget_bytes: int,
    raw_budget_bytes: int,
) -> tuple[list[tuple[list[str], list[list[int]], list[list[int]]]], str | None]:
    """Split a GET into sub-batches that fit the owner's staging buffer.

    ``addrs[i]`` / ``sizes[i]`` are scatter-gather lists (K/V or multi-layer
    segments) for key ``i``. ``usable_budget_bytes`` caps a multi-key batch;
    ``raw_budget_bytes`` is the hard per-key cap.

    Returns ``(batches, oversize_key)``. Aborts with ``([], key)`` if any
    single key exceeds ``raw_budget_bytes``; otherwise ``oversize_key`` is
    ``None``.
    """
    batches: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
    batch_keys: list[str] = []
    batch_addrs: list[list[int]] = []
    batch_sizes: list[list[int]] = []
    batch_bytes = 0

    for key, addr, size in zip(keys, addrs, sizes, strict=True):
        key_bytes = _estimate_disk_offload_staging_bytes(size)
        if key_bytes > raw_budget_bytes:
            return [], key
        if key_bytes > usable_budget_bytes:
            if batch_keys:
                batches.append((batch_keys, batch_addrs, batch_sizes))
                batch_keys, batch_addrs, batch_sizes = [], [], []
                batch_bytes = 0
            batches.append(([key], [addr], [size]))
            continue
        if batch_keys and batch_bytes + key_bytes > usable_budget_bytes:
            batches.append((batch_keys, batch_addrs, batch_sizes))
            batch_keys, batch_addrs, batch_sizes = [], [], []
            batch_bytes = 0
        batch_keys.append(key)
        batch_addrs.append(addr)
        batch_sizes.append(size)
        batch_bytes += key_bytes

    if batch_keys:
        batches.append((batch_keys, batch_addrs, batch_sizes))
    return batches, None


def _call_replica_predicate(replica_desc: Any, method_name: str) -> bool:
    method = getattr(replica_desc, method_name, None)
    if method is None:
        return False
    try:
        return bool(method())
    except Exception:
        return False


def _classify_replica_tier(replica_descs: Any) -> str:
    if not replica_descs:
        return "unknown"
    try:
        replica_desc = replica_descs[0]
    except (IndexError, KeyError, TypeError):
        return "unknown"

    if _call_replica_predicate(replica_desc, "is_memory_replica"):
        return "memory"
    if _call_replica_predicate(
        replica_desc, "is_disk_replica"
    ) or _call_replica_predicate(replica_desc, "is_local_disk_replica"):
        return "disk"
    return "unknown"


def _get_replica_tiers_by_key(store: Any, keys: list[str]) -> dict[str, str]:
    tiers_by_key = {key: "unknown" for key in keys}
    try:
        replica_descs_by_key = store.batch_get_replica_desc(keys)
    except Exception as e:
        logger.warning(
            "Failed to get Mooncake replica descriptors for tier logging "
            "(batch_keys=%d, error=%s); marking tiers unknown",
            len(keys),
            e,
        )
        return tiers_by_key

    for key in keys:
        if hasattr(replica_descs_by_key, "get"):
            replica_descs = replica_descs_by_key.get(key)
        else:
            try:
                replica_descs = replica_descs_by_key[key]
            except (KeyError, TypeError):
                replica_descs = None
        tiers_by_key[key] = _classify_replica_tier(replica_descs)
    return tiers_by_key


def _log_mooncake_load_tier_summary(
    req_id: str,
    batch_keys: list[str],
    load_results: list[int],
    tiers_by_key: dict[str, str],
) -> None:
    tier_counts = {"memory": 0, "disk": 0, "unknown": 0}
    bytes_by_tier = {"memory": 0, "disk": 0, "unknown": 0}
    success_keys = 0
    failed_keys = 0

    for index, key in enumerate(batch_keys):
        tier = tiers_by_key.get(key, "unknown")
        if tier not in tier_counts:
            tier = "unknown"
        tier_counts[tier] += 1

        value = load_results[index] if index < len(load_results) else -1
        if value >= 0:
            success_keys += 1
            bytes_by_tier[tier] += int(value)
        else:
            failed_keys += 1

    logger.info(
        "Mooncake load tier summary: req_id=%s batch_keys=%d "
        "memory_keys=%d disk_keys=%d unknown_keys=%d "
        "success_keys=%d failed_keys=%d bytes_by_tier=%s",
        req_id,
        len(batch_keys),
        tier_counts["memory"],
        tier_counts["disk"],
        tier_counts["unknown"],
        success_keys,
        failed_keys,
        bytes_by_tier,
    )


# ============================================================
# Transfer Threads
# ============================================================


class KVTransferThread(threading.Thread):
    """Base class for async KV cache transfer threads."""

    def __init__(
        self,
        store: Any,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        ready_event: threading.Event,
        name: str,
        record_operation: Callable[..., None] | None = None,
        request_queue: queue.Queue[Any] | None = None,
        max_keys_per_batch: int = DEFAULT_MAX_KEYS_PER_BATCH,
    ):
        super().__init__(daemon=True, name=name)
        self.store = store
        # Mooncake transports queue one transfer per key; thousands of keys in
        # one call overflow the TCP lane queue and fail the whole batch.
        self.max_keys_per_batch = max_keys_per_batch
        self.ready_event = ready_event
        self.block_size = block_size
        self.tp_rank = tp_rank
        self.token_databases = token_databases
        self._record_operation_cb = record_operation
        self.done_task_lock = threading.Lock()
        self.request_queue: queue.Queue[Any] = request_queue or queue.Queue()
        self.finished_requests: set[str] = set()
        self.kv_event_lock = threading.Lock()
        self.kv_events: list[BlockStored] = []

    def add_request(self, request: ReqMeta) -> None:
        self.request_queue.put(request)

    def get_and_clear_finished_requests(self) -> set[str]:
        with self.done_task_lock:
            finished = self.finished_requests.copy()
            self.finished_requests.clear()
        return finished

    def set_finished_request(self, req_id: str):
        with self.done_task_lock:
            self.finished_requests.add(req_id)

    def run(self):
        self.ready_event.set()
        while True:
            request_data = None
            try:
                request_data = self.request_queue.get()
                if request_data is None:
                    logger.warning("Received a None request!")
                    self.request_queue.task_done()
                    continue
                self._handle_request(request_data)
            except Exception:
                req_id = getattr(request_data, "req_id", "<unknown>")
                logger.exception("Error in %s (req=%s)", self.name, req_id)

    def _handle_request(self, req_meta: Any):
        pass

    def _record_operation(
        self,
        operation: str,
        start_time: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        if self._record_operation_cb is None:
            return
        self._record_operation_cb(
            operation=operation,
            duration_seconds=time.perf_counter() - start_time,
            num_keys=num_keys,
            num_bytes=num_bytes,
            status=status,
            num_failed_keys=num_failed_keys,
        )

    def update_kv_event(self, events: list[BlockStored]):
        with self.kv_event_lock:
            self.kv_events.extend(events)

    def get_kv_events(self) -> list[BlockStored]:
        with self.kv_event_lock:
            events = self.kv_events.copy()
            self.kv_events.clear()
        return events


class _SendQueue(queue.Queue):
    """FIFO whose priority items go ahead of every normal item, in order."""

    def _init(self, maxsize: int) -> None:
        super()._init(maxsize)
        self.priority: collections.deque[Any] = collections.deque()

    def _qsize(self) -> int:
        return len(self.priority) + len(self.queue)

    def _get(self) -> Any:
        return self.priority.popleft() if self.priority else self.queue.popleft()

    def put_priority(self, item: Any) -> None:
        with self.not_full:
            self.priority.append(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()


class KVCacheStoreSendingThread(KVTransferThread):
    """Background thread for storing KV cache blocks to the store."""

    def __init__(
        self,
        store: Any,
        coord: MooncakeStoreCoordinator,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        put_step: int,
        kv_role: str,
        ready_event: threading.Event,
        enable_kv_event: bool = False,
        replicate_config: Any = None,
        record_operation: Callable[..., None] | None = None,
        max_keys_per_batch: int = DEFAULT_MAX_KEYS_PER_BATCH,
        group_to_bundle: dict[int, CoalescedGroupBundle] | None = None,
        c4a_export_slab: _C4AExportHostSlab | None = None,
        c4a_group_ids: frozenset[int] = frozenset(),
    ):
        super().__init__(
            store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreSendingThread",
            record_operation=record_operation,
            request_queue=_SendQueue(),
            max_keys_per_batch=max_keys_per_batch,
        )
        if _INJECT_HANDOFF_PUT_DELAY_S:
            logger.warning(
                "UKV_INJECT_HANDOFF_PUT_DELAY_MS=%d (test only): every handoff "
                "export stalls before it reads",
                int(_INJECT_HANDOFF_PUT_DELAY_S * 1000),
            )
        self.put_step = put_step
        self.coord = coord
        self.kv_role = kv_role
        self.group_to_bundle = group_to_bundle or {}
        self.c4a_export_slab = c4a_export_slab
        self.c4a_group_ids = c4a_group_ids
        self.stored_requests: defaultdict[str, int] = defaultdict(int)
        self.enable_kv_event = enable_kv_event
        # Caller always passes a non-None ReplicateConfig — see
        # MooncakeStoreWorker.__init__ where store_replicate_config is built.
        self.replicate_config = replicate_config

        # Pause store requests when CPU/disk offloading is under pressure.
        self._store_pressure_active = False
        self._skip_store_requests: set[str] = set()

        # Per-request high-water mark of tokens actually persisted; the next
        # batch resumes here, so pressure-skipped or failed ranges are retried.
        self._saved_offset: dict[str, int] = {}
        # Exports that left some selected key out of the store.
        self._failed_exports: set[str] = set()

    def add_priority_request(self, request: ReqMeta) -> None:
        """Queue ahead of every non-priority store (handoff exports)."""
        assert isinstance(self.request_queue, _SendQueue)
        self.request_queue.put_priority(request)

    def take_export_failed(self, export_id: str) -> bool:
        with self.done_task_lock:
            if export_id in self._failed_exports:
                self._failed_exports.discard(export_id)
                return True
            return False

    def add_stored_request(self, req_id: str):
        with self.done_task_lock:
            self.stored_requests[req_id] += 1

    def dec_stored_request(self, req_id: str, *, export: bool = False):
        failed: bool | None = None
        with self.done_task_lock:
            if req_id in self.stored_requests:
                self.stored_requests[req_id] -= 1
                # Decided under the lock: once the count is 0 the model
                # thread may drop the entry and no longer report the export.
                if export and ctrl_channel.ENABLED and not self.stored_requests[req_id]:
                    failed = req_id in self._failed_exports
                    self._failed_exports.discard(req_id)
        if failed is not None:
            ctrl_channel.send_export_done(req_id, failed=failed)

    def delete_finished_stored_request(self, req_id: str):
        with self.done_task_lock:
            if req_id in self.stored_requests:
                del self.stored_requests[req_id]
            self._skip_store_requests.discard(req_id)
            self._saved_offset.pop(req_id, None)

    def _record_saved(self, req_id: str, token_len: int) -> None:
        # Guard on liveness so a concurrent finish/preempt pop isn't recreated.
        with self.done_task_lock:
            if req_id in self.stored_requests:
                self._saved_offset[req_id] = token_len

    def _should_skip_request(self, req_id: str) -> bool:
        with self.done_task_lock:
            return self._store_pressure_active and req_id in self._skip_store_requests

    def _mark_request_skipped_for_pressure(self, req_id: str) -> bool:
        with self.done_task_lock:
            already_skipped = req_id in self._skip_store_requests
            self._store_pressure_active = True
            self._skip_store_requests.add(req_id)
        return already_skipped

    def _clear_store_pressure(self) -> bool:
        with self.done_task_lock:
            if not self._store_pressure_active and not self._skip_store_requests:
                return False
            self._store_pressure_active = False
            self._skip_store_requests.clear()
        return True

    def _handle_request(self, req_meta: ReqMeta):
        # Cache hits are always a multiple of ``lcm_block_size`` tokens, which
        # is also ``store_mask``'s precondition.
        lcm_block_size = self.coord.lcm_block_size
        token_len = req_meta.token_len_chunk // lcm_block_size * lcm_block_size
        block_ids_per_group = req_meta.block_ids
        req_id = req_meta.req_id
        current_event = req_meta.current_event

        if req_id not in self.stored_requests:
            if self.c4a_export_slab is not None:
                self.c4a_export_slab.release(req_id)
            self.request_queue.task_done()
            return

        handoff_of = req_meta.handoff_of
        if handoff_of is not None and not get_handoff_export_gate().start(handoff_of):
            # The gate already let the consumer bind: its writebacks may
            # rewrite the pages, so this copy must not read them at all.
            logger.warning(
                "Mooncake handoff export dropped: request=%s export=%s "
                "(owner binding already released)",
                handoff_of,
                req_id,
            )
            if self.c4a_export_slab is not None:
                self.c4a_export_slab.release(req_id)
            self._mark_export_failed(req_id)
            self.dec_stored_request(req_id, export=req_meta.is_export)
            self.request_queue.task_done()
            return

        # Decrement the in-flight counter and signal task_done() in `finally`
        # so the scheduler can release the GPU blocks it pinned for this
        # request (via `delay_free_blocks`) even when the store path raises.
        stored = False
        try:
            if handoff_of is not None and _INJECT_HANDOFF_PUT_DELAY_S:
                time.sleep(_INJECT_HANDOFF_PUT_DELAY_S)
            if token_len == 0:
                stored = True
                return

            if self._should_skip_request(req_id):
                logger.debug(
                    "Skipping Mooncake store for request %s while CPU/disk "
                    "offloading is under pressure",
                    req_id,
                )
                return

            # Resume from where this rank left off; only the new suffix is saved.
            save_start = self._saved_offset.get(req_id, 0)

            # Within each lcm region only per-spec relevant chunks are loaded
            # (e.g., SWA or linear attn), so mask out irrelevant chunks
            if req_meta.page_masks is not None:
                assert save_start == 0
                store_masks = req_meta.page_masks
            else:
                store_masks = self.coord.store_mask(
                    token_len,
                    save_start,
                    num_prompt_tokens=req_meta.num_prompt_tokens,
                )

            c4a_skip_below = int(getattr(req_meta, "c4a_skip_save_below_token", 0) or 0)
            starts: list[int] = []
            ends: list[int] = []
            keys: list[str] = []
            kv_event_block_hashes: list[BlockHash] = []
            group_indices: list[int] = []
            item_bundles: list[CoalescedGroupBundle | None] = []
            seen_bundles: set[int] = set()
            for g_idx, db in enumerate(self.token_databases):
                bundle = self.group_to_bundle.get(g_idx)
                if bundle is not None:
                    if bundle.bundle_id in seen_bundles:
                        continue
                    seen_bundles.add(bundle.bundle_id)
                    if not bundle.local_member_groups:
                        continue
                    bundle_has_c4a = bool(
                        c4a_skip_below > 0
                        and self.c4a_group_ids
                        and any(
                            m in self.c4a_group_ids for m in bundle.local_member_groups
                        )
                    )
                    # Verify all local members share an identical store mask
                    # on this step; fall back to uncoalesced per-group writes
                    # if an export lease dropped pages asymmetrically.
                    rep_local = bundle.local_member_groups[0]
                    ref_mask = store_masks[rep_local]
                    if all(
                        store_masks[m] == ref_mask
                        for m in bundle.local_member_groups[1:]
                    ):
                        rep_db = self.token_databases[rep_local]
                        put_step_rank = (
                            self.tp_rank + bundle.bundle_id
                        ) % self.put_step
                        for start, end, block_hash in rep_db.process_tokens(
                            token_len,
                            req_meta.block_hashes,
                            mask_num=save_start,
                            chunk_mask=ref_mask,
                            put_step=self.put_step,
                            put_step_rank=put_step_rank,
                        ):
                            if bundle_has_c4a and start < c4a_skip_below:
                                continue
                            starts.append(start)
                            ends.append(end)
                            keys.append(
                                PoolKey.build_key_string(
                                    bundle.key_prefix, block_hash.hex()
                                )
                            )
                            if self.enable_kv_event:
                                kv_event_block_hashes.append(block_hash)
                            group_indices.append(rep_local)
                            item_bundles.append(bundle)
                        continue
                    # Asymmetric mask fallback: emit individual keys for local members.
                    for m_idx in bundle.local_member_groups:
                        m_db = self.token_databases[m_idx]
                        put_step_rank = (self.tp_rank + m_idx) % self.put_step
                        is_c4a_m = c4a_skip_below > 0 and m_idx in self.c4a_group_ids
                        for start, end, block_hash in m_db.process_tokens(
                            token_len,
                            req_meta.block_hashes,
                            mask_num=save_start,
                            chunk_mask=store_masks[m_idx],
                            put_step=self.put_step,
                            put_step_rank=put_step_rank,
                        ):
                            if is_c4a_m and start < c4a_skip_below:
                                continue
                            starts.append(start)
                            ends.append(end)
                            keys.append(m_db.key_for(block_hash))
                            if self.enable_kv_event:
                                kv_event_block_hashes.append(block_hash)
                            group_indices.append(m_idx)
                            item_bundles.append(None)
                    continue

                # Rotate the stride phase per group to balance load across ranks.
                put_step_rank = (self.tp_rank + g_idx) % self.put_step
                is_c4a_g = c4a_skip_below > 0 and g_idx in self.c4a_group_ids
                for start, end, block_hash in db.process_tokens(
                    token_len,
                    req_meta.block_hashes,
                    mask_num=save_start,
                    chunk_mask=store_masks[g_idx],
                    put_step=self.put_step,
                    put_step_rank=put_step_rank,
                ):
                    if is_c4a_g and start < c4a_skip_below:
                        continue
                    starts.append(start)
                    ends.append(end)
                    keys.append(db.key_for(block_hash))
                    if self.enable_kv_event:
                        kv_event_block_hashes.append(block_hash)
                    group_indices.append(g_idx)
                    item_bundles.append(None)

            if not keys:
                stored = True
                self._record_saved(req_id, token_len)
                return

            # Check which blocks already exist (dedup)
            save_exists_start = time.perf_counter()
            try:
                exists_states = self.store.batch_is_exist(keys)
            except Exception:
                self._record_operation(
                    "save_exists",
                    save_exists_start,
                    len(keys),
                    status="error",
                    num_failed_keys=len(keys),
                )
                raise
            self._record_operation(
                "save_exists",
                save_exists_start,
                len(keys),
            )
            missing_indices = [
                i for i, exists in enumerate(exists_states) if exists != 1
            ]

            if not missing_indices:
                stored = True
                self._record_saved(req_id, token_len)
                return

            if len(missing_indices) != len(keys):
                starts = [starts[i] for i in missing_indices]
                ends = [ends[i] for i in missing_indices]
                keys = [keys[i] for i in missing_indices]
                if self.enable_kv_event:
                    kv_event_block_hashes = [
                        kv_event_block_hashes[i] for i in missing_indices
                    ]
                group_indices = [group_indices[i] for i in missing_indices]
                item_bundles = [item_bundles[i] for i in missing_indices]

            logger.debug(
                "Storing KV cache for %d blocks (groups=%s) for request %s",
                len(keys),
                set(group_indices),
                req_id,
            )

            addrs: list[list[int]] = []
            sizes: list[list[int]] = []
            stored_events: list[BlockStored] = []
            # parent_block_hash chains live within a group, not across.
            if self.enable_kv_event:
                prev_key_per_group: dict[int, Any] = {}
                new_block_hashes = [
                    maybe_convert_block_hash(bh) for bh in kv_event_block_hashes
                ]

            staged_overrides = req_meta.c4a_staged_overrides
            for idx, (s, e, g_idx, bundle) in enumerate(
                zip(starts, ends, group_indices, item_bundles, strict=True)
            ):
                db = self.token_databases[g_idx]
                override = (
                    staged_overrides.get(
                        ("bundle", bundle.bundle_id, s)
                        if bundle is not None
                        else ("group", g_idx, s)
                    )
                    if staged_overrides is not None
                    else None
                )
                if override is not None:
                    addr, size = override
                elif bundle is not None:
                    addr, size, _ = _prepare_coalesced_value(
                        self.token_databases,
                        bundle.local_member_groups,
                        s,
                        e,
                        block_ids_per_group,
                    )
                else:
                    addr, size, _ = db.prepare_value(s, e, block_ids_per_group[g_idx])
                addrs.append(addr)
                sizes.append(size)

                if self.enable_kv_event:
                    token_ids = (
                        req_meta.token_ids[s:e]
                        if req_meta.token_ids is not None
                        else None
                    )
                    stored_event = BlockStored(
                        block_hashes=[new_block_hashes[idx]],
                        parent_block_hash=prev_key_per_group.get(g_idx),
                        token_ids=token_ids,
                        block_size=db.block_size,
                        lora_id=None,
                        medium="cpu",
                        lora_name=None,
                        group_idx=g_idx,
                    )
                    stored_events.append(stored_event)
                    prev_key_per_group[g_idx] = new_block_hashes[idx]

            if current_event is not None:
                current_event.synchronize()

            batch_bytes = _sum_batch_bytes(sizes)
            put_start = time.perf_counter()
            try:
                res = []
                for lo in range(0, len(keys), self.max_keys_per_batch):
                    hi = lo + self.max_keys_per_batch
                    res.extend(
                        self.store.batch_put_from_multi_buffers(
                            keys[lo:hi],
                            addrs[lo:hi],
                            sizes[lo:hi],
                            self.replicate_config,
                        )
                    )
                failed = [i for i, v in enumerate(res) if v < 0]
                self._record_operation(
                    "save_put",
                    put_start,
                    len(keys),
                    num_bytes=batch_bytes,
                    status="partial_failure" if failed else "ok",
                    num_failed_keys=len(failed),
                )
                if failed:
                    failed_codes = set(res[i] for i in failed)
                    logger.warning(
                        "batch_put failed: %d/%d keys failed "
                        "(codes=%s, batch_bytes=%d, num_keys=%d), "
                        "first_key=%s",
                        len(failed),
                        len(keys),
                        failed_codes,
                        batch_bytes,
                        len(keys),
                        keys[0] if keys else "N/A",
                    )
                    if (
                        MOONCAKE_NO_AVAILABLE_HANDLE in failed_codes
                        and not self._mark_request_skipped_for_pressure(req_id)
                    ):
                        logger.warning(
                            "Detected Mooncake CPU/disk offloading pressure "
                            "(NO_AVAILABLE_HANDLE); skipping future store "
                            "batches for request %s until a later store "
                            "batch succeeds",
                            req_id,
                        )
                else:
                    stored = True
                    self._record_saved(req_id, token_len)
                    if self._clear_store_pressure():
                        logger.info(
                            "Mooncake CPU/disk offloading pressure cleared "
                            "after a successful store batch"
                        )
            except Exception as e:
                self._record_operation(
                    "save_put",
                    put_start,
                    len(keys),
                    num_bytes=batch_bytes,
                    status="error",
                    num_failed_keys=len(keys),
                )
                logger.error("Failed to put key %s, error: %s", keys, e)

            if self.enable_kv_event and stored_events:
                self.update_kv_event(stored_events)
        finally:
            if self.c4a_export_slab is not None:
                self.c4a_export_slab.release(req_id)
            if handoff_of is not None:
                get_handoff_export_gate().finish(handoff_of)
            if req_meta.is_export and not stored:
                self._mark_export_failed(req_id)
            self.dec_stored_request(req_id, export=req_meta.is_export)
            self.request_queue.task_done()

    def _mark_export_failed(self, export_id: str) -> None:
        # Before the in-flight count drops, so the worker sees it with the
        # export's completion.
        with self.done_task_lock:
            self._failed_exports.add(export_id)


class KVCacheStoreRecvingThread(KVTransferThread):
    """Background thread for loading KV cache blocks from the store."""

    def __init__(
        self,
        store: Any,
        coord: MooncakeStoreCoordinator,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        ready_event: threading.Event,
        disk_offload_buffer_budget_bytes: int | None = None,
        record_operation: Callable[..., None] | None = None,
        request_queue: queue.Queue[Any] | None = None,
        max_keys_per_batch: int = DEFAULT_MAX_KEYS_PER_BATCH,
        finished_cond: threading.Condition | None = None,
        worker_rank: int = 0,
        world_size: int = 1,
        group_to_bundle: dict[int, CoalescedGroupBundle] | None = None,
    ):
        super().__init__(
            store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreRecvingThread",
            record_operation=record_operation,
            request_queue=request_queue,
            max_keys_per_batch=max_keys_per_batch,
        )
        # Shared by the worker's recv threads; notified on every finished load.
        self._finished_cond = finished_cond
        self._worker_rank = worker_rank
        self._world_size = world_size
        # _invalid_block_ids can be access by both the Worker and RecvingThread
        self._invalid_block_ids_lock = threading.Lock()
        self._invalid_block_ids: set[int] = set()
        self.disk_offload_buffer_budget_bytes = disk_offload_buffer_budget_bytes
        self.usable_disk_offload_buffer_budget_bytes = (
            None
            if disk_offload_buffer_budget_bytes is None
            else _get_usable_disk_offload_buffer_budget_bytes(
                disk_offload_buffer_budget_bytes
            )
        )
        self.coord = coord
        self.group_to_bundle = group_to_bundle or {}

    def _add_load_error_block_ids(self, block_ids: list[int]) -> None:
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)

    def get_and_clear_block_ids_with_load_errors(self) -> set[int]:
        with self._invalid_block_ids_lock:
            invalid_block_ids = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid_block_ids

    def set_finished_request(
        self, req_id: str, *, invalid_blocks: tuple[int, ...] = ()
    ):
        if ctrl_channel.ENABLED:
            ctrl_channel.send_load_done(
                req_id,
                rank=self._worker_rank,
                world=self._world_size,
                invalid_block_ids=invalid_blocks,
            )
            if self._finished_cond is not None:
                with self._finished_cond:
                    self._finished_cond.notify_all()
            return
        super().set_finished_request(req_id)
        if self._finished_cond is not None:
            with self._finished_cond:
                self._finished_cond.notify_all()

    def finished_among(self, req_ids: set[str]) -> set[str]:
        """The ``req_ids`` finished but not yet collected, without clearing."""
        with self.done_task_lock:
            return req_ids & self.finished_requests

    def _handle_request(self, req_meta: ReqMeta):
        token_len = req_meta.load_spec.token_len  # type: ignore[union-attr]
        req_id = req_meta.req_id
        mask_num = (
            req_meta.load_spec.vllm_cached_tokens  # type: ignore[union-attr]
            // self.block_size
            * self.block_size
        )

        # Skip chunks the consumer's per-group spec wouldn't populate
        # locally (e.g. SWA pre-window) even if the producer stored them.
        load_mask_per_group = self.coord.load_mask(req_meta.block_hashes, token_len)

        addr_list: list[list[int]] = []
        size_list: list[list[int]] = []
        key_list: list[str] = []
        block_id_list: list[int] = []
        seen_bundles: set[int] = set()
        for g_idx, db in enumerate(self.token_databases):
            bundle = self.group_to_bundle.get(g_idx)
            if bundle is not None:
                if bundle.bundle_id in seen_bundles:
                    continue
                seen_bundles.add(bundle.bundle_id)
                if not bundle.local_member_groups:
                    continue
                rep_local = bundle.local_member_groups[0]
                rep_db = self.token_databases[rep_local]
                mask = load_mask_per_group[rep_local]
                for start, end, block_hash in rep_db.process_tokens(
                    token_len, req_meta.block_hashes, mask_num
                ):
                    chunk_idx = start // rep_db.block_size
                    if chunk_idx >= len(mask) or not mask[chunk_idx]:
                        continue
                    addr, size, block_id = _prepare_coalesced_value(
                        self.token_databases,
                        bundle.local_member_groups,
                        start,
                        end,
                        req_meta.block_ids,
                    )
                    key_list.append(
                        PoolKey.build_key_string(bundle.key_prefix, block_hash.hex())
                    )
                    addr_list.append(addr)
                    size_list.append(size)
                    block_id_list.append(block_id)
                continue

            mask = load_mask_per_group[g_idx]
            for start, end, block_hash in db.process_tokens(
                token_len, req_meta.block_hashes, mask_num
            ):
                chunk_idx = start // db.block_size
                if chunk_idx >= len(mask) or not mask[chunk_idx]:
                    continue
                addr, size, block_id = db.prepare_value(
                    start, end, req_meta.block_ids[g_idx]
                )
                key_list.append(db.key_for(block_hash))
                addr_list.append(addr)
                size_list.append(size)
                block_id_list.append(block_id)

        if not key_list:
            # Every loaded group's layers sit on other pipeline stages.
            self.set_finished_request(req_id)
            self.request_queue.task_done()
            return
        # Rotate aligned lists by tp_rank for load balancing.
        rotation = self.tp_rank % len(key_list)
        key_list_c = _rotate_list(key_list, rotation)
        addr_list_c = _rotate_list(addr_list, rotation)
        size_list_c = _rotate_list(size_list, rotation)
        block_id_list_c = _rotate_list(block_id_list, rotation)

        load_batches = [(key_list_c, addr_list_c, size_list_c, block_id_list_c)]
        if self.usable_disk_offload_buffer_budget_bytes is not None:
            total_staging_bytes = sum(
                _estimate_disk_offload_staging_bytes(size) for size in size_list_c
            )
            if total_staging_bytes > self.usable_disk_offload_buffer_budget_bytes:
                assert self.disk_offload_buffer_budget_bytes is not None
                split_batches, oversized_key = _split_disk_offload_load_batches(
                    key_list_c,
                    addr_list_c,
                    size_list_c,
                    self.usable_disk_offload_buffer_budget_bytes,
                    self.disk_offload_buffer_budget_bytes,
                )
                if oversized_key is not None:
                    oversized_key_index = key_list_c.index(oversized_key)
                    # Mark every block: we skip the whole request, and the
                    # tp_rank rotation means oversized_key isn't necessarily
                    # the first block in the request's original order.
                    if not ctrl_channel.ENABLED:
                        self._add_load_error_block_ids(block_id_list_c)
                    oversized_key_bytes = _estimate_disk_offload_staging_bytes(
                        size_list_c[oversized_key_index]
                    )
                    logger.warning(
                        "Skipping Mooncake load for request %s because key %s "
                        "requires %d staging bytes, exceeding budget %d",
                        req_id,
                        oversized_key,
                        oversized_key_bytes,
                        self.disk_offload_buffer_budget_bytes,
                    )
                    self.set_finished_request(
                        req_id, invalid_blocks=tuple(block_id_list_c)
                    )
                    self.request_queue.task_done()
                    return
                load_batches = []
                block_id_offset = 0
                for batch_keys, batch_addrs, batch_sizes in split_batches:
                    next_block_id_offset = block_id_offset + len(batch_keys)
                    batch_block_ids = block_id_list_c[
                        block_id_offset:next_block_id_offset
                    ]
                    load_batches.append(
                        (batch_keys, batch_addrs, batch_sizes, batch_block_ids)
                    )
                    block_id_offset = next_block_id_offset

        load_batches = [
            (
                batch_keys[lo : lo + self.max_keys_per_batch],
                batch_addrs[lo : lo + self.max_keys_per_batch],
                batch_sizes[lo : lo + self.max_keys_per_batch],
                batch_block_ids[lo : lo + self.max_keys_per_batch],
            )
            for batch_keys, batch_addrs, batch_sizes, batch_block_ids in load_batches
            for lo in range(0, len(batch_keys), self.max_keys_per_batch)
        ]

        def unloaded_after(index: int) -> list[int]:
            # Blocks of sub-batches never attempted: rank rotation can put
            # earlier prefix positions there, so they must be reported too.
            return [
                block_id for batch in load_batches[index + 1 :] for block_id in batch[3]
            ]

        current_batch_keys: list[str] = key_list_c
        current_batch_block_ids: list[int] = block_id_list_c
        batch_index = 0
        batch_bytes = 0
        req_invalid_blocks: list[int] = []
        try:
            for batch_index, (
                batch_keys,
                batch_addrs,
                batch_sizes,
                batch_block_ids,
            ) in enumerate(load_batches):
                current_batch_keys = batch_keys
                current_batch_block_ids = batch_block_ids
                batch_bytes = _sum_batch_bytes(batch_sizes)
                tiers_by_key: dict[str, str] | None = None
                if envs.VLLM_MOONCAKE_STORE_TIER_LOG:
                    tiers_by_key = _get_replica_tiers_by_key(self.store, batch_keys)
                # Reset so the recorded RPC duration excludes tier lookup.
                load_get_start = time.perf_counter()
                res = self.store.batch_get_into_multi_buffers(
                    batch_keys, batch_addrs, batch_sizes
                )
                if tiers_by_key is not None:
                    _log_mooncake_load_tier_summary(
                        req_id, batch_keys, res, tiers_by_key
                    )
                failed = [
                    (key, value, block_id)
                    for key, value, block_id in zip(
                        batch_keys, res, batch_block_ids, strict=True
                    )
                    if value < 0
                ]
                self._record_operation(
                    "load_get",
                    load_get_start,
                    len(batch_keys),
                    num_bytes=batch_bytes,
                    status="partial_failure" if failed else "ok",
                    num_failed_keys=len(failed),
                )
                if failed:
                    req_invalid_blocks = [
                        block_id for _, _, block_id in failed
                    ] + unloaded_after(batch_index)
                    if not ctrl_channel.ENABLED:
                        self._add_load_error_block_ids(req_invalid_blocks)
                    logger.warning(
                        "Failed to get %d Mooncake keys from sub-batch "
                        "(batch_keys=%d, first_failures=%s)",
                        len(failed),
                        len(batch_keys),
                        [(key, value) for key, value, _ in failed[:3]],
                    )
                    break
        except Exception as e:
            req_invalid_blocks = current_batch_block_ids + unloaded_after(batch_index)
            if not ctrl_channel.ENABLED:
                self._add_load_error_block_ids(req_invalid_blocks)
            self._record_operation(
                "load_get",
                load_get_start,
                len(current_batch_keys),
                num_bytes=batch_bytes,
                status="error",
                num_failed_keys=len(current_batch_keys),
            )
            logger.warning(
                "Failed to get Mooncake sub-batch %s, error: %s",
                current_batch_keys[:3],
                e,
            )

        self.set_finished_request(req_id, invalid_blocks=tuple(req_invalid_blocks))
        self.request_queue.task_done()


# ============================================================
# Store Worker
# ============================================================


def _window_tokens(spec: Any) -> int:
    return getattr(spec, "sliding_window", None) or spec.block_size


class _ChunkHashes:
    """A lookup's per-chunk hashes, converted once per block size and span."""

    def __init__(
        self, coord: MooncakeStoreCoordinator, block_hashes: Sequence[BlockHash]
    ):
        self._coord = coord
        self._block_hashes = block_hashes
        self._views: dict[int, Sequence[BlockHash]] = {}
        self._spans: dict[tuple[int, int, int], list[bytes]] = {}
        self._hexes: dict[tuple[int, int, int], list[str]] = {}

    def _view(self, spec: Any) -> Sequence[BlockHash]:
        view = self._views.get(spec.block_size)
        if view is None:
            view = self._coord.block_hashes_for_spec(self._block_hashes, spec)
            self._views[spec.block_size] = view
        return view

    def num_chunks(self, spec: Any) -> int:
        return len(self._view(spec))

    def span(self, spec: Any, first: int, last: int) -> list[bytes]:
        key = (spec.block_size, first, last)
        span = self._spans.get(key)
        if span is None:
            view = self._view(spec)
            span = self._spans[key] = [bytes(view[c]) for c in range(first, last)]
        return span

    def span_hex(self, spec: Any, first: int, last: int) -> list[str]:
        key = (spec.block_size, first, last)
        hexes = self._hexes.get(key)
        if hexes is None:
            hexes = self._hexes[key] = [h.hex() for h in self.span(spec, first, last)]
        return hexes


class _RangeCheckedPool(ExternalCachedBlockPool):
    """Pool of each group's present block hashes that flags a read of a
    group's block outside the hashes ``checked`` for it (groups not in
    ``checked`` were fully checked).
    """

    def __init__(
        self, present: dict[int, set[bytes]], checked: dict[int, set[bytes]]
    ) -> None:
        super().__init__()
        self._present = present
        self._checked = checked
        self.escaped = False

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        h = bytes(block_hash)
        for g in group_ids:
            if h not in self._present.get(g, ()):
                checked = self._checked.get(g)
                if checked is not None and h not in checked:
                    self.escaped = True
                return None
        return [self._present_block] * len(group_ids)


class MooncakeStoreWorker:
    """Worker-side component for MooncakeStoreConnector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        try:
            from mooncake.store import (  # type: ignore
                MooncakeDistributedStore,
                ReplicateConfig,
            )
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/"
                "en/build.md to run vLLM with MooncakeStoreConnector."
            ) from e

        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        self._vllm_config = vllm_config
        self._cmd_subscriber: ctrl_channel.CommandSubscriber | None = None
        self._export_ids_lock = threading.Lock()
        self._submitted_handoff_export_ids: collections.deque[str] = collections.deque(
            maxlen=4096
        )
        self._kv_storage_bytes: dict[int, torch.Tensor] = {}
        self._c4a_group_ids: frozenset[int] = frozenset()
        self._c4a_export_slab: _C4AExportHostSlab | None = None

        self.dp_rank = get_mooncake_dp_engine_index(parallel_config)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.pp_size = parallel_config.pipeline_parallel_size
        self.pp_rank = (parallel_config.rank // self.tp_size) % self.pp_size
        self._world_size = getattr(
            parallel_config, "world_size", self.tp_size * self.pp_size
        )
        self._worker_rank = parallel_config.rank % self._world_size

        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.dcp_size = get_dcp_group().world_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0

        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.load_async = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "load_async", True
        )
        self.cache_config = vllm_config.cache_config
        self.block_size, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.num_layers = model_config.get_num_layers(parallel_config)

        self.use_mla = False
        if (
            hasattr(model_config, "use_mla")
            and isinstance(model_config.use_mla, bool)
            and model_config.use_mla
        ):
            self.use_mla = True

        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()

        if self.num_kv_head < self.tp_size and self.dcp_size <= 1:
            # Dedup: TP ranks holding the same KV heads stripe PUTs across
            # one shared key namespace. DCP splits the TP group, so with
            # DCP>1 those ranks have different `@dcpN` namespaces and
            # striping would leave keys unwritten (OBJECT_NOT_FOUND on
            # GET). PCP is outer to TP (pcp_rank is constant within a TP
            # group), so it needs no guard.
            self.put_step = self.tp_size // self.num_kv_head
            self.head_or_tp_rank = self.tp_rank // self.put_step
        else:
            self.head_or_tp_rank = self.tp_rank
            self.put_step = 1

        cache_prefix = str(
            vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                "cache_prefix", ""
            )
        )
        if self.pp_size > 1:
            # A key's value is this stage's layer slice of a block, so two
            # deployments that split the layers differently (or a
            # single-stage one) must never share a key; the store has no
            # invalidation to recover from a mismatched hit.
            cache_prefix = "@".join(
                filter(
                    None, (cache_prefix, f"ppsplit:{kv_cache_config.pp_layer_split}")
                )
            )
        self.metadata = KeyMetadata(
            model_name=model_config.model.rstrip("/").split("/")[-1],
            tp_rank=self.head_or_tp_rank,
            pcp_rank=self.pcp_rank,
            dcp_rank=self.dcp_rank,
            pp_rank=self.pp_rank,
            cache_prefix=cache_prefix,
        )

        # Initialize MooncakeDistributedStore with its own TransferEngine
        store_config = MooncakeStoreConfig.load_from_config()
        extra_config = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config
            else {}
        )
        self.store = MooncakeDistributedStore()
        local_ip = get_ip()
        local_hostname = rdma_utils.get_requester_local_hostname(local_ip)
        ret = self.store.setup(
            local_hostname,
            store_config.metadata_server,
            store_config.global_segment_size,
            store_config.local_buffer_size,
            store_config.protocol,
            store_config.device_name,
            store_config.master_server_address,
        )
        if ret != 0:
            msg = "Initialize MooncakeDistributedStore failed."
            logger.error(msg)
            raise RuntimeError(msg)

        preferred_segment = rdma_utils.get_configured_preferred_segment(extra_config)
        self.preferred_segment = preferred_segment
        self.max_keys_per_batch = int(
            extra_config.get("max_keys_per_batch", DEFAULT_MAX_KEYS_PER_BATCH)
        )
        self.store_replicate_config = ReplicateConfig()
        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment

        logger.info(
            "Mooncake mode=%s (global_segment_size=%d, local_buffer_size=%d, "
            "preferred_segment=%s, enable_offload=%s)",
            store_config.mode,
            store_config.global_segment_size,
            store_config.local_buffer_size,
            preferred_segment or "<none>",
            store_config.enable_offload,
        )
        if store_config.mode == "embedded":
            if store_config.enable_offload and preferred_segment is None:
                logger.warning(
                    "enable_offload is set in embedded mode without "
                    "preferred_segment; SSD tier will only see puts that "
                    "happen to land on the owner segment."
                )
            if preferred_segment is not None:
                logger.warning(
                    "preferred_segment=%s with mode=embedded: rank-"
                    "contributed segments will be idle.",
                    preferred_segment,
                )
        elif (
            store_config.mode == "standalone-store" and not store_config.enable_offload
        ):
            logger.warning(
                "standalone-store mode without enable_offload: large prefills "
                "may exceed the owner DirectIO budget."
            )

        self.disk_offload_buffer_budget_bytes = (
            DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES
            if store_config.enable_offload
            else None
        )

        # Start lookup server on rank 0 for scheduler-side prefix queries
        self.lookup_server: LookupKeyServer | None = None
        if vllm_config.parallel_config.rank == 0:
            self.lookup_server = LookupKeyServer(self, vllm_config)

        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = False
        if kv_event_config and kv_event_config.enable_kv_cache_events:
            self.enable_kv_events = True

        self.kv_send_thread: KVCacheStoreSendingThread | None = None
        # Pool of load-receive threads
        self.kv_recv_threads: list[KVCacheStoreRecvingThread] = []
        self.num_recv_threads = max(1, envs.VLLM_MOONCAKE_LOAD_RECV_THREADS)
        self.recv_request_queue: queue.Queue[ReqMeta] = queue.Queue()
        self._recv_finished_cond = threading.Condition()
        # Loads the latest get_finished() queued and has not yet returned.
        self._step_issued_loads: set[str] = set()
        self.finished_store_req: set[str] = set()
        self._kv_connector_stats_lock = threading.Lock()
        self.kv_connector_stats = MooncakeStoreConnectorStats()

        self._kv_cache_config = kv_cache_config
        self.coord = make_store_coordinator(
            vllm_config, kv_cache_config, self.block_size, self.hash_block_size
        )
        self._kv_cache_groups: list[KVCacheGroupSpec] = self.coord.kv_cache_groups
        # Finalized-prefix exports queued to the send thread / finished (and
        # of those, failed) since the last worker metadata.
        self._export_ids: set[str] = set()
        self._finished_exports: list[str] = []
        self._failed_exports: list[str] = []
        if ctrl_channel.ENABLED:
            # The send thread reports finished exports itself.
            ctrl_channel.init_sender(vllm_config)
        # One ChunkedTokenDatabase per group; addresses populated in
        # register_kv_caches once the kv-cache layout is known.
        self.token_dbs: list[ChunkedTokenDatabase] = [
            ChunkedTokenDatabase(
                dataclasses.replace(self.metadata, group_id=g_idx),
                g.kv_cache_spec.block_size,
                hash_block_size=self.hash_block_size,
            )
            for g_idx, g in enumerate(self._kv_cache_groups)
        ]
        self._coalesced_bundles: tuple[CoalescedGroupBundle, ...] = ()
        self._group_to_bundle: dict[int, CoalescedGroupBundle] = {}
        self._bundle_lookup_prefixes: dict[int, tuple[str, ...]] = {}
        self._init_lookup_key_prefixes()

    def _init_lookup_key_prefixes(self) -> None:
        """Prepare per-group key prefixes across parallel rank namespaces.

        A group's keys exist only in the namespaces of the pipeline stages
        holding its layers; under the Unified KV layout most groups (one per
        C4A layer) live on a single stage.
        """
        # (tp_rank, pcp_rank, dcp_rank) namespaces within one stage
        if self.dcp_size > 1:
            # DCP reuses the TP workers and splits each TP group into
            # contiguous DCP groups, so dcp_rank == tp_rank % dcp_size.
            # Store/load paths do not apply KV-head dedup under DCP
            stage_namespaces = tuple(
                (tp_rank, pcp_rank, tp_rank % self.dcp_size)
                for pcp_rank in range(self.pcp_size)
                for tp_rank in range(self.tp_size)
            )
        else:
            # Without DCP, TP ranks that share a KV head write identical KV, so
            # lookup only needs one TP namespace per unique KV head.
            tp_count = min(self.tp_size, self.num_kv_head)
            stage_namespaces = tuple(
                (tp_rank, pcp_rank, 0)
                for pcp_rank in range(self.pcp_size)
                for tp_rank in range(tp_count)
            )

        self._stage_namespaces = stage_namespaces
        self._lookup_key_prefixes = tuple(
            tuple(
                PoolKey.build_prefix(
                    db.metadata,
                    tp_rank=tp_rank,
                    pcp_rank=pcp_rank,
                    dcp_rank=dcp_rank,
                    pp_rank=pp_rank,
                )
                for tp_rank, pcp_rank, dcp_rank in stage_namespaces
                for pp_rank in (
                    self._kv_cache_config.group_pp_ranks(g_idx)
                    if self.pp_size > 1
                    else range(self.pp_size)
                )
            )
            for g_idx, db in enumerate(self.token_dbs)
        )

    def _init_coalesced_bundles(self) -> None:
        """Initialize coalesced packed-block bundles once ``holds_layers`` is set."""
        if os.environ.get(
            "UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK", "0"
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            return
        bundles, group_to_bundle = _build_coalesced_bundles(self.coord, self.token_dbs)
        if not bundles:
            return
        bundle_prefixes: dict[int, tuple[str, ...]] = {}
        for bundle in bundles:
            if self.pp_size > 1:
                pp_ranks = sorted(
                    {
                        r
                        for m in bundle.member_groups
                        for r in self._kv_cache_config.group_pp_ranks(m)
                    }
                )
            else:
                pp_ranks = list(range(self.pp_size))
            rep_meta = self.token_dbs[bundle.rep_group].metadata
            bundle_prefixes[bundle.bundle_id] = tuple(
                _coalesced_key_prefix(
                    PoolKey.build_prefix(
                        rep_meta,
                        tp_rank=tp_rank,
                        pcp_rank=pcp_rank,
                        dcp_rank=dcp_rank,
                        pp_rank=pp_rank,
                    ),
                    bundle.tag,
                    bundle.block_size,
                )
                for tp_rank, pcp_rank, dcp_rank in self._stage_namespaces
                for pp_rank in pp_ranks
            )
        self._coalesced_bundles = bundles
        self._group_to_bundle = group_to_bundle
        self._bundle_lookup_prefixes = bundle_prefixes
        logger.info(
            "Mooncake packed-block key coalescing active: %d bundles "
            "covering %d/%d groups (local_members=%s)",
            len(bundles),
            len(group_to_bundle),
            len(self.token_dbs),
            [list(b.local_member_groups) for b in bundles],
        )

    def register_cross_layers_kv_caches(self, kv_cache: torch.Tensor) -> None:
        """Register a cross-layers KV cache tensor.

        Wraps the unified tensor in a single-entry dict so that the
        existing stride-based logic in register_kv_caches() produces
        the correct single-segment result (block_len = page_size * num_layers).
        """
        self.register_kv_caches({"__cross_layer__": kv_cache})

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Register KV cache tensors and start transfer threads."""
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        # Resolve each entry to a representative tensor for storage
        # deduplication. For attention layers the value is already a tensor;
        # for Mamba layers it is a list of tensors that all share the same
        # underlying raw storage, so we take the first one.
        def _repr_tensor(v: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
            assert isinstance(v, torch.Tensor | list)
            return v if isinstance(v, torch.Tensor) else v[0]

        assert self.cache_config.num_gpu_blocks is not None
        self.num_blocks = self.cache_config.num_gpu_blocks

        seen_ptrs: set[int] = set()
        addrs: list[int] = []
        block_lens: list[int] = []
        # Blocks-first storages only: storage address -> per-block frame bytes.
        frames: dict[int, int] = {}

        for value in kv_caches.values():
            cache = _repr_tensor(value)
            cache_storage = cache.untyped_storage()
            base_addr = cache_storage.data_ptr()
            if base_addr in seen_ptrs:
                continue
            seen_ptrs.add(base_addr)
            region_len = cache_storage.nbytes()
            self._kv_storage_bytes[base_addr] = torch.empty(
                0, dtype=torch.uint8, device=cache_storage.device
            ).set_(cache_storage, 0, (region_len,), (1,))

            ret = self.store.register_buffer(base_addr, region_len)
            if ret != 0:
                logger.error(
                    "register_buffer failed for addr %#x len %d: %d",
                    base_addr,
                    region_len,
                    ret,
                )

            # Detect layout via stride: a dim whose byte-stride exceeds
            # page_size_bytes is an outer segment dim (e.g. the K/V dim of
            # FlashAttn's (2, num_blocks, ...)). FlashInfer/MLA's blocks-
            # outermost layout has no such dim and yields a single segment.
            el = cache.element_size()
            page_size_bytes = region_len // self.num_blocks
            outer_dims = [
                d for d in range(cache.ndim) if cache.stride(d) * el > page_size_bytes
            ]
            if not outer_dims:
                # Blocks-first layout (FlashInfer / MLA): one segment.
                addrs.append(base_addr)
                block_lens.append(page_size_bytes)
                frames[base_addr] = page_size_bytes
            else:
                # K/V-first layout (FlashAttn / ROCm): split segments.
                seg_stride = cache.stride(outer_dims[0]) * el
                for idx in range(cache.shape[outer_dims[0]]):
                    addrs.append(base_addr + idx * seg_stride)
                    block_lens.append(seg_stride // self.num_blocks)

        layer_slices = self._layer_slices(kv_caches, frames)
        if layer_slices is None:
            from vllm.v1.unified_kv.config import (
                get_unified_kv_config,
                use_producer_c4a_permutation,
            )

            if use_producer_c4a_permutation(get_unified_kv_config()):
                # A regrouped bundle block holds a different page per layer.
                raise RuntimeError(
                    "UNIFIED_KV_PRODUCER_C4A_PERMUTE needs per-layer store "
                    "addressing, but the KV caches are not page-contiguous "
                    "layer views."
                )
        logger.info(
            "Registered KV caches: num_groups=%d, num_segments=%d, num_blocks=%d, "
            "addressing=%s",
            len(self.token_dbs),
            len(addrs),
            self.num_blocks,
            "frames"
            if layer_slices is None
            else "layer slices, bytes per group block "
            + str([sum(n for _, _, n in group) for group in layer_slices]),
        )

        for g_idx, db in enumerate(self.token_dbs):
            db.set_kv_caches_base_addr(addrs)
            db.set_block_len(block_lens)
            if not self._kv_cache_groups[g_idx].layer_names:
                # Another pipeline stage holds every layer of this group.
                db.set_layer_slices([])
                continue
            db.set_layer_slices(None if layer_slices is None else layer_slices[g_idx])

        self._init_coalesced_bundles()
        self._init_c4a_export_slab()

        # Start transfer threads
        if self.kv_role in ["kv_producer", "kv_both"]:
            ready_event_sending = threading.Event()
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                self.put_step,
                self.kv_role,
                ready_event_sending,
                self.enable_kv_events,
                self.store_replicate_config,
                record_operation=self._record_kv_connector_operation,
                max_keys_per_batch=self.max_keys_per_batch,
                group_to_bundle=self._group_to_bundle,
                c4a_export_slab=self._c4a_export_slab,
                c4a_group_ids=self._c4a_group_ids,
            )
            self.kv_send_thread.start()

        self.kv_recv_threads = []
        ready_events_recving = []
        for i in range(self.num_recv_threads):
            ready_event_recving = threading.Event()
            recv_thread = KVCacheStoreRecvingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                ready_event_recving,
                disk_offload_buffer_budget_bytes=self.disk_offload_buffer_budget_bytes,
                record_operation=self._record_kv_connector_operation,
                request_queue=self.recv_request_queue,
                max_keys_per_batch=self.max_keys_per_batch,
                finished_cond=self._recv_finished_cond,
                worker_rank=self._worker_rank,
                world_size=self._world_size,
                group_to_bundle=self._group_to_bundle,
            )
            recv_thread.name = f"KVCacheStoreRecvingThread-{i}"
            recv_thread.start()
            self.kv_recv_threads.append(recv_thread)
            ready_events_recving.append(ready_event_recving)
        for ready_event_recving in ready_events_recving:
            ready_event_recving.wait()
        logger.info(
            "Started %d Mooncake KV-load receive thread(s)", self.num_recv_threads
        )
        if ctrl_channel.cmd_channel_enabled() and self._cmd_subscriber is None:
            self._cmd_subscriber = ctrl_channel.CommandSubscriber(
                ctrl_channel.cmd_channel_address(self._vllm_config),
                self._handle_oob_command,
                topics=(
                    ctrl_channel.CMD_HANDOFF_EXPORTS,
                    ctrl_channel.CMD_HANDOFF_AND_C4A_SWAPS,
                    ctrl_channel.CMD_STORE_LOADS,
                ),
            )

    def _layer_slices(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
        frames: dict[int, int],
    ) -> list[list[tuple[int, int, int]]] | None:
        """Per group, the ``(block 0 address, block stride, bytes)`` of its pages.

        A blocks-first storage frame holds every layer that can own the block:
        under hybrid allocation the largest group's page, and under the Unified
        KV packed layout one slot per layer (a C4A bundle block carries 21
        layers, each its own group). Keying a group's whole frame would store
        other layers' slots, so each group addresses only its own layers'
        pages. Returns None (whole frames) unless every layer is a page-
        contiguous blocks-first view of a registered storage.
        """
        result: list[list[tuple[int, int, int]]] = []
        for group in self._kv_cache_groups:
            segments: list[tuple[int, int, int]] = []
            for name in group.layer_names:
                tensor = kv_caches.get(name)
                if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
                    return None
                storage_ptr = tensor.untyped_storage().data_ptr()
                frame = frames.get(storage_ptr)
                element_size = tensor.element_size()
                if (
                    frame is None
                    or tensor.shape[0] != self.num_blocks
                    or tensor.stride(0) * element_size != frame
                    or not tensor[0].is_contiguous()
                ):
                    return None
                offset = tensor.data_ptr() - storage_ptr
                nbytes = tensor[0].numel() * element_size
                if offset < 0 or offset + nbytes > frame:
                    return None
                segments.append((tensor.data_ptr(), frame, nbytes))
            merged: list[tuple[int, int, int]] = []
            for base, stride, nbytes in sorted(set(segments)):
                if merged:
                    last_base, last_stride, last_nbytes = merged[-1]
                    if last_stride == stride and last_base + last_nbytes == base:
                        merged[-1] = (last_base, stride, last_nbytes + nbytes)
                        continue
                    if last_stride == stride and base < last_base + last_nbytes:
                        return None
                merged.append((base, stride, nbytes))
            result.append(merged)
        return result

    def start_load_kv(
        self,
        metadata: MooncakeStoreConnectorMetadata,
    ):
        """No-op: loads are issued in get_finished() for overlap."""
        pass

    def wait_for_save(
        self,
        metadata: MooncakeStoreConnectorMetadata,
    ):
        """No-op: stores are issued in get_finished() for overlap."""
        pass

    def get_finished(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata,
    ) -> tuple[set[str], set[str]]:
        """Issue all I/O and get completed send/recv request IDs.

        All load and store I/O requests are issued here (after model
        compute is launched on the compute stream) for better
        compute-I/O overlap.
        """
        # Issue async loads
        self._step_issued_loads = set()
        for request in meta.requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue

            load_spec.token_len = load_spec.kvpool_cached_tokens
            self._step_issued_loads.add(request.req_id)
            self.recv_request_queue.put(request)

        assert self.load_async, "load_async must be True for better performance."
        # Issue stores with CUDA event synchronization
        if self.kv_role in ["kv_producer", "kv_both"]:
            current_event = None
            for request in meta.requests:
                if request.can_save:
                    current_event = torch.cuda.Event()
                    current_event.record()
                    break

            for request in meta.requests:
                if not request.can_save:
                    continue
                request.current_event = current_event
                assert self.kv_send_thread is not None
                if request.is_export:
                    with self._export_ids_lock:
                        self._export_ids.add(request.req_id)
                self.kv_send_thread.add_stored_request(request.req_id)
                if request.handoff_of is not None:
                    self.kv_send_thread.add_priority_request(request)
                else:
                    self.kv_send_thread.add_request(request)

            if (
                self.kv_send_thread is not None
                and (
                    os.environ.get("UNIFIED_KV_STORE_SYNC_FINAL_PUT") == "1"
                    or os.environ.get("UNIFIED_KV_STANDALONE_C4A_PERMUTE") == "1"
                )
                and any(
                    r.can_save and r.is_last_chunk and not r.is_export
                    for r in meta.requests
                )
            ):
                self.kv_send_thread.request_queue.join()

        # Check completion of previously queued transfers
        done_sending = (
            self._get_and_clear_finished_sending(finished_req_ids, meta)
            if self.kv_role in ["kv_producer", "kv_both"]
            else set()
        )

        done_recving: set[str] = set()
        if self.load_async:
            for recv_thread in self.kv_recv_threads:
                done_recving |= recv_thread.get_and_clear_finished_requests()
        self._step_issued_loads -= done_recving

        logger.debug(
            "Completed send: %d, recv: %d, tp_rank: %d",
            len(done_sending),
            len(done_recving),
            self.tp_rank,
        )
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        block_ids: set[int] = set()
        for recv_thread in self.kv_recv_threads:
            block_ids |= recv_thread.get_and_clear_block_ids_with_load_errors()
        return block_ids

    def poll_late_recv(self, wait_s: float = 0.0) -> tuple[set[str], set[int]]:
        """Loads finished since get_finished(), and the failed blocks.

        The finished set is taken first: a recv thread records a load's
        failed blocks before marking it finished, so every returned load's
        errors are in the second set.
        """
        if wait_s > 0 and self._step_issued_loads:
            self._wait_for_recving(self._step_issued_loads, wait_s)
        done_recving: set[str] = set()
        for recv_thread in self.kv_recv_threads:
            done_recving |= recv_thread.get_and_clear_finished_requests()
        self._step_issued_loads -= done_recving
        return done_recving, self.get_block_ids_with_load_errors()

    def _wait_for_recving(self, req_ids: set[str], timeout_s: float) -> bool:
        """Wait until every load in ``req_ids`` finished; False on timeout."""
        pending = set(req_ids)
        deadline = time.monotonic() + timeout_s
        with self._recv_finished_cond:
            while True:
                for recv_thread in self.kv_recv_threads:
                    pending -= recv_thread.finished_among(pending)
                if not pending:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._recv_finished_cond.wait(remaining)

    def _init_c4a_export_slab(self) -> None:
        """Allocate and register the pinned host slab for pre-swap C4A exports."""
        from vllm.v1.unified_kv.c4a_permutation import build_producer_layer_geometry
        from vllm.v1.unified_kv.config import (
            defer_c4a_swap_until_handoff,
            get_unified_kv_config,
        )

        ukv_cfg = get_unified_kv_config()
        if not defer_c4a_swap_until_handoff(ukv_cfg) or self.kv_role not in (
            "kv_producer",
            "kv_both",
        ):
            return
        slab_mb = int(os.environ.get("UNIFIED_KV_C4A_EXPORT_SLAB_MB", "512"))
        if slab_mb <= 0 or len(self._kv_storage_bytes) != 1:
            return
        geometry = build_producer_layer_geometry(ukv_cfg, self._kv_cache_config)
        local_c4a = tuple(
            sorted(
                {
                    geometry.group_id_by_layer[name]
                    for name in geometry.partial_layers
                    if self.token_dbs[geometry.group_id_by_layer[name]].holds_layers
                }
            )
        )
        if not local_c4a:
            return
        self._c4a_group_ids = frozenset(local_c4a)

        def _group_chunk_bytes(gid: int) -> int:
            slices = self.token_dbs[gid].layer_slices
            if slices is not None:
                return sum(n for _, _, n in slices)
            return sum(self.token_dbs[gid].block_len)

        slot_bytes = sum(_group_chunk_bytes(gid) for gid in local_c4a)
        for gid in local_c4a:
            bundle = self._group_to_bundle.get(gid)
            if bundle is not None:
                slot_bytes = max(
                    slot_bytes,
                    sum(_group_chunk_bytes(m) for m in bundle.local_member_groups),
                )
        if slot_bytes <= 0:
            return
        slab = _C4AExportHostSlab(slot_bytes, slab_mb * 1024 * 1024)
        ret = self.store.register_buffer(slab.base_ptr, slab.total_bytes)
        if ret != 0:
            logger.warning(
                "Failed to register C4A export slab (%d bytes, ret=%d); "
                "falling back to synchronous export drain before C4A swap.",
                slab.total_bytes,
                ret,
            )
            return
        self._c4a_export_slab = slab
        logger.info(
            "Mooncake C4A pre-swap export slab registered: slots=%d "
            "slot_bytes=%d total_mb=%.1f groups=%s",
            slab.num_slots,
            slab.slot_bytes,
            slab.total_bytes / (1024 * 1024),
            list(local_c4a),
        )

    def _stage_c4a_handoff_export(self, req_meta: ReqMeta, stream: Any = None) -> bool:
        """Snapshot private pre-swap C4A chunks of ``req_meta`` into pinned RAM.

        Queued on ``stream`` right before ``swap_packed_slots`` runs on the
        same ``stream``, establishing a strict hardware happens-before edge
        (``export_d2h < swap_packed_slots``) with zero GPU HBM reservation.
        """
        h = req_meta.c4a_first_private_page
        slab = self._c4a_export_slab
        if (
            h is None
            or slab is None
            or not self._c4a_group_ids
            or len(self._kv_storage_bytes) != 1
        ):
            return False
        storage_base_ptr, storage_bytes = next(iter(self._kv_storage_bytes.items()))
        token_len = req_meta.token_len_chunk
        if req_meta.page_masks is not None:
            store_masks = req_meta.page_masks
        else:
            store_masks = self.coord.store_mask(
                token_len, 0, num_prompt_tokens=req_meta.num_prompt_tokens
            )

        c4a_skip_below = int(getattr(req_meta, "c4a_skip_save_below_token", 0) or 0)
        items: list[tuple[str, int, int, list[int], list[int]]] = []
        seen_bundles: set[int] = set()
        for g_idx in sorted(self._c4a_group_ids):
            bundle = self._group_to_bundle.get(g_idx)
            if bundle is not None:
                if bundle.bundle_id in seen_bundles:
                    continue
                seen_bundles.add(bundle.bundle_id)
                if not bundle.local_member_groups:
                    continue
                rep_local = bundle.local_member_groups[0]
                ref_mask = store_masks[rep_local]
                if all(
                    store_masks[m] == ref_mask for m in bundle.local_member_groups[1:]
                ):
                    rep_db = self.token_dbs[rep_local]
                    put_step_rank = (self.tp_rank + bundle.bundle_id) % self.put_step
                    for start, end, _ in rep_db.process_tokens(
                        token_len,
                        req_meta.block_hashes,
                        mask_num=0,
                        chunk_mask=ref_mask,
                        put_step=self.put_step,
                        put_step_rank=put_step_rank,
                    ):
                        if start < c4a_skip_below or start // rep_db.block_size < h:
                            continue
                        s_addrs, s_sizes, _ = _prepare_coalesced_value(
                            self.token_dbs,
                            bundle.local_member_groups,
                            start,
                            end,
                            req_meta.block_ids,
                        )
                        items.append(
                            ("bundle", bundle.bundle_id, start, s_addrs, s_sizes)
                        )
                    continue
                target_groups: Sequence[int] = [
                    m for m in bundle.local_member_groups if m in self._c4a_group_ids
                ]
            else:
                target_groups = (g_idx,)

            for m_idx in target_groups:
                m_db = self.token_dbs[m_idx]
                put_step_rank = (self.tp_rank + m_idx) % self.put_step
                for start, end, _ in m_db.process_tokens(
                    token_len,
                    req_meta.block_hashes,
                    mask_num=0,
                    chunk_mask=store_masks[m_idx],
                    put_step=self.put_step,
                    put_step_rank=put_step_rank,
                ):
                    if start < c4a_skip_below or start // m_db.block_size < h:
                        continue
                    s_addrs, s_sizes, _ = m_db.prepare_value(
                        start, end, req_meta.block_ids[m_idx]
                    )
                    items.append(("group", m_idx, start, s_addrs, s_sizes))

        if not items:
            req_meta.c4a_staged_overrides = {}
            return True

        try:
            slots = slab.acquire(req_meta.req_id, len(items))
        except BufferError:
            return False

        overrides: dict[tuple[str, int, int], tuple[list[int], list[int]]] = {}
        try:
            if storage_bytes.is_cuda:
                dev = storage_bytes.device
                use_stream = (
                    stream if stream is not None else torch.cuda.current_stream(dev)
                )
                ctx_dev = torch.cuda.device(dev)
                ctx_stream = torch.cuda.stream(use_stream)
            else:
                use_stream = None
                ctx_dev = None
                ctx_stream = None

            if ctx_dev is not None and ctx_stream is not None:
                ctx_dev.__enter__()
                ctx_stream.__enter__()
            try:
                # Direct async Device-to-Host DMA copies onto the pinned host
                # slab: uses the hardware PCIe Copy Engine (0 SMs, 0 temporary
                # GPU HBM allocations) so it runs in parallel with 100%-SM
                # prefill GEMMs/FlashMLA on the model thread.
                for (kind, id_, start, s_addrs, s_sizes), slot_idx in zip(
                    items, slots, strict=True
                ):
                    if len(s_addrs) == 1:
                        sz = s_sizes[0]
                        rel_off = s_addrs[0] - storage_base_ptr
                        slab.buffer[slot_idx, :sz].copy_(
                            storage_bytes[rel_off : rel_off + sz],
                            non_blocking=storage_bytes.is_cuda,
                        )
                        overrides[(kind, id_, start)] = (
                            [slab.slot_ptr(slot_idx)],
                            [sz],
                        )
                    else:
                        cursor = 0
                        base_ptr = slab.slot_ptr(slot_idx)
                        d_addrs: list[int] = []
                        d_sizes: list[int] = []
                        for addr, sz in zip(s_addrs, s_sizes, strict=True):
                            rel_off = addr - storage_base_ptr
                            slab.buffer[slot_idx, cursor : cursor + sz].copy_(
                                storage_bytes[rel_off : rel_off + sz],
                                non_blocking=storage_bytes.is_cuda,
                            )
                            d_addrs.append(base_ptr + cursor)
                            d_sizes.append(sz)
                            cursor += sz
                        overrides[(kind, id_, start)] = (d_addrs, d_sizes)

                if storage_bytes.is_cuda and use_stream is not None:
                    ev = torch.cuda.Event()
                    ev.record(use_stream)
                    req_meta.current_event = ev
            finally:
                if ctx_stream is not None:
                    ctx_stream.__exit__(None, None, None)
                if ctx_dev is not None:
                    ctx_dev.__exit__(None, None, None)
        except Exception:
            slab.release(req_meta.req_id)
            raise

        req_meta.c4a_staged_overrides = overrides
        return True

    def _handle_oob_command(self, kind: str, payload: Any) -> None:
        if kind == ctrl_channel.CMD_HANDOFF_EXPORTS:
            self.submit_handoff_exports_now(payload)
            return
        if kind == ctrl_channel.CMD_HANDOFF_AND_C4A_SWAPS:
            from vllm.distributed.kv_transfer import (
                get_kv_transfer_group,
                has_kv_transfer_group,
            )

            batch_id, exports, commits, discards = payload
            if has_kv_transfer_group():
                get_kv_transfer_group().submit_handoff_and_c4a_swaps_now(
                    exports, commits, discards
                )
            else:
                if exports is not None:
                    self.submit_handoff_exports_now(exports)
            if commits and os.environ.get("UNIFIED_KV_STANDALONE_C4A_PERMUTE") == "1":
                par = self._vllm_config.parallel_config
                world = par.pipeline_parallel_size * par.tensor_parallel_size
                rank = self.pp_rank * par.tensor_parallel_size + self.tp_rank
                ctrl_channel.send_c4a_swap_done(int(batch_id), rank=rank, world=world)
            return
        if kind == ctrl_channel.CMD_STORE_LOADS:
            self.submit_store_loads_now(payload)
            return
        if kind in (
            ctrl_channel.CMD_NIXL_IMPORT_READS,
            ctrl_channel.CMD_PEER_FETCH_INSTALLS,
        ):
            # Handled by NixlConnector's OOB subscriber.
            return
        logger.warning("Unknown out-of-band Mooncake command: %r", kind)

    def submit_handoff_exports_now(
        self, requests: Sequence[ReqMeta], stream: Any = None
    ) -> tuple[set[str], bool]:
        """Queue handoff exports ahead of every other store, out of band.

        Each holds its request's owner binding on this rank until it stopped
        reading, so the consumer's first decode step waits for it. When
        ``c4a_first_private_page`` is set on a request, its private C4A chunks
        are staged into ``_c4a_export_slab`` on ``stream`` before queueing so a
        subsequent ``swap_packed_slots`` on ``stream`` never races the export.
        """
        if (
            isinstance(requests, tuple)
            and requests
            and not isinstance(requests[0], ReqMeta)
        ):
            # Unwrap MultiConnector tuple (one entry per child connector).
            flat: list[ReqMeta] = []
            for child in requests:
                if child:
                    flat.extend(child)
            requests = flat
        staged_handoffs: set[str] = set()
        needs_join_fallback = False
        if self.kv_send_thread is None:
            return staged_handoffs, needs_join_fallback
        for request in requests:
            with self._export_ids_lock:
                if request.req_id in self._submitted_handoff_export_ids:
                    continue
                self._submitted_handoff_export_ids.append(request.req_id)
                self._export_ids.add(request.req_id)
            if request.c4a_first_private_page is not None:
                if self._stage_c4a_handoff_export(request, stream=stream):
                    if request.handoff_of is not None:
                        staged_handoffs.add(request.handoff_of)
                else:
                    needs_join_fallback = True
            self.kv_send_thread.add_stored_request(request.req_id)
            self.kv_send_thread.add_priority_request(request)
        if needs_join_fallback:
            self.kv_send_thread.request_queue.join()
        return staged_handoffs, needs_join_fallback

    def submit_store_loads_now(self, requests: Sequence[ReqMeta]) -> None:
        """Queue async store loads directly to the worker's recv threads."""
        if (
            isinstance(requests, tuple)
            and requests
            and not isinstance(requests[0], ReqMeta)
        ):
            flat: list[ReqMeta] = []
            for child in requests:
                if child:
                    flat.extend(child)
            requests = flat
        for request in requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue
            load_spec.token_len = load_spec.kvpool_cached_tokens
            self.recv_request_queue.put(request)

    def build_connector_worker_meta(self) -> MooncakeStoreWorkerMetadata | None:
        if not self._finished_exports:
            return None
        finished = dict.fromkeys(self._finished_exports, 1)
        failed = tuple(self._failed_exports)
        self._finished_exports.clear()
        self._failed_exports.clear()
        return MooncakeStoreWorkerMetadata(finished, failed)

    def _record_kv_connector_operation(
        self,
        operation: str,
        duration_seconds: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        with self._kv_connector_stats_lock:
            self.kv_connector_stats.record_operation(
                operation=operation,
                duration_seconds=duration_seconds,
                num_keys=num_keys,
                num_bytes=num_bytes,
                status=status,
                num_failed_keys=num_failed_keys,
            )

    def get_kv_connector_stats(self) -> MooncakeStoreConnectorStats | None:
        with self._kv_connector_stats_lock:
            if self.kv_connector_stats.is_empty():
                return None
            kv_connector_stats = self.kv_connector_stats
            self.kv_connector_stats = MooncakeStoreConnectorStats()
            return kv_connector_stats

    def _get_and_clear_finished_sending(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata,
    ) -> set[str]:
        assert self.kv_send_thread is not None
        finished_sending: set[str] = set()

        # A failed put still counts as done: the scheduler only waits for the
        # send thread to stop reading the pinned blocks.
        with self._export_ids_lock:
            export_ids = tuple(self._export_ids)
        for export_id in export_ids:
            if self.kv_send_thread.stored_requests.get(export_id) == 0:
                with self._export_ids_lock:
                    self._export_ids.discard(export_id)
                self.kv_send_thread.delete_finished_stored_request(export_id)
                if ctrl_channel.ENABLED:
                    continue
                self._finished_exports.append(export_id)
                if self.kv_send_thread.take_export_failed(export_id):
                    self._failed_exports.append(export_id)

        for req_id in meta.preempted_req_ids:
            self.kv_send_thread.delete_finished_stored_request(req_id)

        for req_id in self.kv_send_thread.stored_requests.copy():
            if (
                self.kv_send_thread.stored_requests[req_id] == 0
                and req_id in self.finished_store_req
            ):
                self.finished_store_req.remove(req_id)
                finished_sending.add(req_id)
                self.kv_send_thread.delete_finished_stored_request(req_id)

        for req_id in finished_req_ids:
            req_remain_jobs = self.kv_send_thread.stored_requests.get(req_id)
            if req_remain_jobs == 0:
                finished_sending.add(req_id)
                self.kv_send_thread.delete_finished_stored_request(req_id)
            elif req_remain_jobs is not None:
                self.finished_store_req.add(req_id)

        return finished_sending

    def lookup(self, token_len: int, block_hashes: Sequence[BlockHash]) -> int:
        """Check how many prefix tokens exist in the store.

        Checks across all rank-specific key namespaces that may be loaded.
        The full-attention groups are checked first, the other groups only
        near the hit those allow. If the hit search reads a block of theirs
        outside that span, every candidate block is checked (_lookup_all), so
        the result is always that of checking every candidate block.
        """
        if not block_hashes or token_len <= 0:
            return 0
        if not self._first_chunks_exist(token_len, block_hashes):
            return 0

        chunks = _ChunkHashes(self.coord, block_hashes)
        present: dict[int, set[bytes]] = {}
        prefix_ids = self.coord.prefix_group_ids
        runs = self._check_chunks(prefix_ids, 0, token_len, chunks, present)
        if runs is None:
            return 0
        lcm = self.coord.lcm_block_size
        bound = min(runs.values(), default=token_len) // lcm * lcm
        window_ids = [
            g for g in range(len(self._kv_cache_groups)) if g not in prefix_ids
        ]
        checked: dict[int, set[bytes]] = {}
        if window_ids:
            # Window tails are stored at every retention interval, so the hit
            # is normally within one interval of the full-attention bound.
            span = (
                (self.coord.retention_interval or 0)
                + 4 * lcm
                + max(
                    _window_tokens(self._kv_cache_groups[g].kv_cache_spec)
                    for g in window_ids
                )
            )
            start = max(0, bound - span)
            end = min(token_len, bound + lcm)
            if (
                self._check_chunks(window_ids, start, end, chunks, present, checked)
                is None
            ):
                return 0

        pool = _RangeCheckedPool(present, checked)
        hit_length = self.coord.find_longest_cache_hit_length(
            block_hashes, token_len, pool
        )
        if pool.escaped:
            return self._lookup_all(token_len, block_hashes)
        return hit_length

    def _check_chunks(
        self,
        group_ids: Sequence[int],
        start: int,
        end: int,
        chunks: "_ChunkHashes",
        present: dict[int, set[bytes]],
        checked: dict[int, set[bytes]] | None = None,
    ) -> dict[int, int] | None:
        """Check ``group_ids``' candidate chunks in [start, end) (as
        lookup_mask selects them) and add the present ones to ``present``.

        Returns per group the tokens of its present chunks from chunk 0 on,
        or None if the store failed. ``checked`` gets per group the hashes of
        every chunk in the span, candidate or not.
        """
        masks = self.coord.lookup_mask_range(start, end, group_ids)
        keys: list[str] = []
        selected: list[
            tuple[tuple[int, ...], int, Sequence[int], list[bytes], int]
        ] = []
        group_set = set(group_ids)
        seen_bundles: set[int] = set()
        for g_idx in group_ids:
            bundle = self._group_to_bundle.get(g_idx)
            if bundle is not None:
                if bundle.bundle_id in seen_bundles:
                    continue
                seen_bundles.add(bundle.bundle_id)
                targets = tuple(m for m in bundle.member_groups if m in group_set)
                rep = bundle.rep_group
                spec = self._kv_cache_groups[rep].kv_cache_spec
                key_prefixes = self._bundle_lookup_prefixes[bundle.bundle_id]
                mask = masks.get(rep) if rep in masks else masks[targets[0]]
            else:
                targets = (g_idx,)
                spec = self._kv_cache_groups[g_idx].kv_cache_spec
                key_prefixes = self._lookup_key_prefixes[g_idx]
                mask = masks[g_idx]

            block_size = spec.block_size
            first = min(end // block_size, cdiv(start, block_size))
            last = min(end // block_size, chunks.num_chunks(spec))
            span = chunks.span(spec, first, last)
            indices: Sequence[int]
            if mask is None:
                indices = range(first, last)
                hashes, hexes = span, chunks.span_hex(spec, first, last)
            else:
                indices = [c for c in range(first, last) if mask[c - first]]
                hashes = [span[c - first] for c in indices]
                hexes = [h.hex() for h in hashes]
            for key_prefix in key_prefixes:
                prefix = PoolKey.build_key_string(key_prefix, "")
                keys.extend([prefix + h for h in hexes])
            selected.append((targets, block_size, indices, hashes, len(key_prefixes)))
            if checked is not None:
                span_set = set(span)
                for m in targets:
                    checked[m] = set(span_set)

        res = self._batch_exist(keys) if keys else []
        if res is None:
            return None
        # A (group, hash) is "present" only when every rank namespace that
        # writes the group has it.
        runs: dict[int, int] = {}
        offset = 0
        for targets, block_size, indices, hashes, count in selected:
            n = len(hashes)
            if count == 1:
                found = [r == 1 for r in res[offset : offset + n]]
            else:
                found = [
                    all(res[offset + j * n + c] == 1 for j in range(count))
                    for c in range(n)
                ]
            offset += count * n
            found_hashes = set(compress(hashes, found))
            if isinstance(indices, range) and indices.start == 0:
                run = found.index(False) if False in found else n
            else:
                run = 0
                for c, p in zip(indices, found):
                    if not p or c != run:
                        break
                    run += 1
            run_tokens = run * block_size
            for m in targets:
                present.setdefault(m, set()).update(found_hashes)
                runs[m] = run_tokens
        return runs

    def _batch_exist(self, keys: list[str]) -> list[int] | None:
        lookup_start = time.perf_counter()
        try:
            res = self.store.batch_is_exist(keys)
        except Exception as e:
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(keys),
                status="error",
                num_failed_keys=len(keys),
            )
            logger.error("Remote connection failed in lookup: %s", e)
            return None
        self._record_kv_connector_operation(
            "lookup_exists",
            time.perf_counter() - lookup_start,
            len(keys),
        )
        return res

    def _lookup_all(self, token_len: int, block_hashes: Sequence[BlockHash]) -> int:
        """lookup() checking every candidate block of every group at once."""
        # Build per-(group, hash) candidate keys expanded across rank namespaces.
        # candidate_meta stores the (targets, hash_bytes, prefix_count) per slice.
        candidate_keys: list[str] = []
        candidate_meta: list[tuple[tuple[int, ...], bytes, int]] = []
        lookup_masks = self.coord.lookup_mask(token_len)
        seen_bundles: set[int] = set()
        for g_idx, db in enumerate(self.token_dbs):
            bundle = self._group_to_bundle.get(g_idx)
            if bundle is not None:
                if bundle.bundle_id in seen_bundles:
                    continue
                seen_bundles.add(bundle.bundle_id)
                rep = bundle.rep_group
                spec_block_size = bundle.block_size
                lookup_mask = lookup_masks[rep]
                key_prefixes = self._bundle_lookup_prefixes[bundle.bundle_id]
                group_hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[rep].kv_cache_spec
                )
                targets = bundle.member_groups
            else:
                spec_block_size = db.block_size
                lookup_mask = lookup_masks[g_idx]
                key_prefixes = self._lookup_key_prefixes[g_idx]
                group_hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[g_idx].kv_cache_spec
                )
                targets = (g_idx,)

            for chunk_id, h in enumerate(group_hashes):
                start_idx = chunk_id * spec_block_size
                if start_idx >= token_len:
                    break
                if lookup_mask is not None and (
                    chunk_id >= len(lookup_mask) or not lookup_mask[chunk_id]
                ):
                    continue
                hash_hex = h.hex()
                for key_prefix in key_prefixes:
                    candidate_keys.append(
                        PoolKey.build_key_string(key_prefix, hash_hex)
                    )
                candidate_meta.append((targets, bytes(h), len(key_prefixes)))

        if not candidate_keys:
            return 0

        res = self._batch_exist(candidate_keys)
        if res is None:
            return 0

        # A (group, hash) is "present" only when every rank namespace that
        # writes the group has it.
        exists_set = set()
        offset = 0
        for targets, hash_bytes, count in candidate_meta:
            if all(res[offset + j] == 1 for j in range(count)):
                for m in targets:
                    exists_set.add((m, hash_bytes))
            offset += count

        _masks, hit_length = self.coord.find_longest_cache_hit(
            block_hashes, token_len, ExternalCachedBlockPool(exists_set)
        )
        return hit_length

    def _first_chunks_exist(
        self, token_len: int, block_hashes: Sequence[BlockHash]
    ) -> bool:
        """Probe the chunk-0 keys every hit needs before the full lookup.

        A miss (the common case for fresh prompts) then costs a handful of
        keys instead of one per (group, chunk).
        """
        keys: list[str] = []
        seen_bundles: set[int] = set()
        for g_idx in self.coord.prefix_group_ids:
            bundle = self._group_to_bundle.get(g_idx)
            if bundle is not None:
                if bundle.bundle_id in seen_bundles:
                    continue
                seen_bundles.add(bundle.bundle_id)
                rep = bundle.rep_group
                db = self.token_dbs[rep]
                hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[rep].kv_cache_spec
                )
                key_prefixes = self._bundle_lookup_prefixes[bundle.bundle_id]
            else:
                db = self.token_dbs[g_idx]
                hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[g_idx].kv_cache_spec
                )
                key_prefixes = self._lookup_key_prefixes[g_idx]

            if token_len < db.block_size or not hashes:
                continue
            hash_hex = hashes[0].hex()
            keys.extend(
                PoolKey.build_key_string(prefix, hash_hex) for prefix in key_prefixes
            )
        if not keys:
            return True
        try:
            exists = self.store.batch_is_exist(keys)
            return all(value == 1 for _, value in zip(keys, exists))
        except Exception as e:
            logger.error("Remote connection failed in lookup probe: %s", e)
            return False

    def get_kv_events(self) -> list[BlockStored]:
        if self.enable_kv_events and self.kv_send_thread is not None:
            return self.kv_send_thread.get_kv_events()
        return []

    def close(self) -> None:
        """Release the MooncakeDistributedStore handle on teardown.

        Closing the store frees its TransferEngine, the registered RDMA
        buffers, and the connection to the master server. Idempotent so it is
        safe to call from both the explicit shutdown path and ``__del__``.
        """
        sub = getattr(self, "_cmd_subscriber", None)
        if sub is not None:
            self._cmd_subscriber = None
            sub.close()
        store = getattr(self, "store", None)
        if store is None:
            return
        self.store = None
        try:
            store.close()
        except Exception as e:
            logger.warning("Error closing MooncakeDistributedStore: %s", e)


# ============================================================
# Lookup Key Server
# ============================================================


class LookupKeyServer:
    """ZMQ server on worker rank 0 for the LookupKey admin channel.

    Handles two request types, tagged at frame 0:
    - ``LOOKUP_MSG``: prefix-cache hit query, returns hit count.
    - ``RESET_MSG``: drains the send thread queue, then runs
      ``store.remove_all(force=True)``. Caller must have paused the
      scheduler first.
    """

    def __init__(
        self,
        store_worker: MooncakeStoreWorker,
        vllm_config: VllmConfig,
    ):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self._ipc_path = socket_path.removeprefix("ipc://")
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

        self.store_worker = store_worker
        self.running = True

        def process_request():
            while self.running:
                all_frames = self.socket.recv_multipart(copy=False)
                msg_type = bytes(all_frames[0])

                if msg_type == LOOKUP_MSG:
                    token_len = int.from_bytes(all_frames[1], byteorder="big")
                    hash_len = int.from_bytes(all_frames[2], byteorder="big")
                    blob = all_frames[3].buffer
                    block_hashes = BlobBlockHashes(blob, hash_len)
                    result = self.store_worker.lookup(token_len, block_hashes)
                    self.socket.send(result.to_bytes(4, "big"))

                elif msg_type == RESET_MSG:
                    try:
                        # Drain in-flight puts before wiping the master;
                        # otherwise stale puts can repopulate it post-reset.
                        # Safe across HMA: store.remove_all wipes the underlying
                        # flat key space, clearing every (group_id, hash) entry.
                        if self.store_worker.kv_send_thread is not None:
                            self.store_worker.kv_send_thread.request_queue.join()
                        self.store_worker.store.remove_all(force=True)
                        logger.info("Mooncake store reset via remove_all succeeded.")
                        self.socket.send(RESP_OK)
                    except Exception as e:
                        logger.error("Mooncake remove_all failed: %s", e)
                        self.socket.send(RESP_ERR)

                else:
                    logger.warning(
                        "LookupKeyServer received unknown msg_type: %r",
                        msg_type,
                    )
                    self.socket.send(RESP_ERR)

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        self.socket.close(linger=0)
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)


# ============================================================
# Lookup Key Client
# ============================================================


@dataclass
class _KeptLookup:
    """A lookup whose result is kept for repeated reads until discarded."""

    token_len: int
    future: Future[int]
    submitted: float
    # Last completed result, served while a refresh is in flight.
    result: int | None = None


class LookupKeyClient:
    """ZMQ client for the LookupKey admin channel.

    Routes both prefix-cache lookups and admin commands (currently:
    ``reset``) to ``LookupKeyServer`` on worker rank 0. The first frame
    of every request is a named tag from ``protocol.py``.
    """

    def __init__(self, vllm_config: VllmConfig, refresh_s: float = 10.0):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )

        # Async lookup support
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="MooncakeLookupClient"
        )
        self.futures: dict[str, Future[int]] = {}
        # Prefetched lookups (see prefetch()); a kept result older than
        # refresh_s is still served, and refreshed for later reads.
        self.kept: dict[str, _KeptLookup] = {}
        self.refresh_s = refresh_s

    def _lookup(self, token_len: int, block_hashes: list[BlockHash]) -> int:
        hash_len = len(block_hashes[0]) if block_hashes else 0
        all_frames = (
            LOOKUP_MSG,
            token_len.to_bytes(4, byteorder="big"),
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
        )
        self.socket.send_multipart(all_frames, copy=False)
        resp = self.socket.recv()
        return int.from_bytes(resp, "big")

    def lookup(
        self,
        req_id: str,
        token_len: int,
        block_hashes: list[BlockHash],
        non_block: bool = False,
        keep: bool = False,
    ) -> int | None:
        """If non_block is True, will return None until the result is ready,
        so the caller retries on a later step. With ``keep``, the result is
        kept for later calls until discard()."""
        if keep:
            return self._lookup_kept(req_id, token_len, block_hashes, non_block)
        future = self.futures.get(req_id)
        if future is None:
            future = self.executor.submit(self._lookup, token_len, list(block_hashes))
            self.futures[req_id] = future
        if non_block and not future.done():
            return None
        try:
            return future.result()
        except Exception as e:
            logger.error("Async Mooncake lookup failed for %s: %s", req_id, e)
            return 0
        finally:
            del self.futures[req_id]

    def prefetch(
        self, req_id: str, token_len: int, block_hashes: list[BlockHash]
    ) -> None:
        """Submit ``req_id``'s lookup now; ``lookup(..., keep=True)`` reads it."""
        self._kept_entry(req_id, token_len, block_hashes)

    def _kept_entry(
        self, req_id: str, token_len: int, block_hashes: list[BlockHash]
    ) -> _KeptLookup:
        entry = self.kept.get(req_id)
        if entry is None or entry.token_len != token_len:
            entry = _KeptLookup(
                token_len,
                self.executor.submit(self._lookup, token_len, list(block_hashes)),
                time.monotonic(),
            )
            self.kept[req_id] = entry
        return entry

    def _lookup_kept(
        self,
        req_id: str,
        token_len: int,
        block_hashes: list[BlockHash],
        non_block: bool,
    ) -> int | None:
        entry = self._kept_entry(req_id, token_len, block_hashes)
        if not entry.future.done():
            if entry.result is not None:
                return entry.result
            if non_block:
                return None
        try:
            entry.result = entry.future.result()
        except Exception as e:
            logger.error("Async Mooncake lookup failed for %s: %s", req_id, e)
            del self.kept[req_id]
            return 0
        now = time.monotonic()
        if now - entry.submitted > self.refresh_s:
            entry.future = self.executor.submit(
                self._lookup, token_len, list(block_hashes)
            )
            entry.submitted = now
        return entry.result

    def discard(self, req_id: str) -> None:
        """Drop any cached/in-flight lookup for ``req_id`` (e.g. on abort)."""
        future = self.futures.pop(req_id, None)
        if future is not None:
            future.cancel()
        entry = self.kept.pop(req_id, None)
        if entry is not None:
            entry.future.cancel()

    def _reset(self) -> bool:
        """Trigger ``store.remove_all(force=True)`` on worker rank 0.

        Ordering assumption: caller MUST ensure no in-flight Mooncake
        lookups or transfers when invoking reset. In RL workflows this
        holds naturally at the step boundary after weight updates and
        rollout drain. Returns True on ACK, False on NACK.
        """
        self.socket.send(RESET_MSG)
        resp = self.socket.recv()
        return bytes(resp) == RESP_OK

    def reset(self) -> bool:
        return self.executor.submit(self._reset).result()

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.socket.close(linger=0)


def get_zmq_rpc_path_lookup(vllm_config: VllmConfig) -> str:
    """Construct IPC path for ZMQ lookup socket."""
    assert vllm_config.kv_transfer_config is not None
    dp_rank = get_mooncake_dp_engine_index(vllm_config.parallel_config)
    base_url = envs.VLLM_RPC_BASE_PATH
    rpc_port = 0
    hostname = socket.gethostname()
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    if "lookup_rpc_port" in extra_config:
        rpc_port = extra_config["lookup_rpc_port"]
    logger.debug("Base URL: %s, RPC Port: %s", base_url, rpc_port)
    return (
        f"ipc://{base_url}/lookup_rpc_port_{rpc_port}_host_{hostname}_dp_rank{dp_rank}"
    )
