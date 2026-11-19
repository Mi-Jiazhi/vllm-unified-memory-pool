# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import json
import os
import queue
import threading
import time
from collections import deque
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _POLL_NOTIFS_WHILE_BUSY,
    NixlBaseConnectorWorker,
    page_sha256,
    pipeline_stage,
    unified_kv_worker_rank,
    unified_kv_world_size,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_WARM_DONE,
)
from vllm.logger import init_logger
from vllm.v1.unified_kv.host_slack import (
    register_host_slack_task,
    unregister_host_slack_task,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_READ_TRACE = os.environ.get("UNIFIED_KV_READ_TRACE") == "1"
# UNIFIED_KV_WARM_TIMING=1 logs, per request, when the static warm READ was
# posted, when it completed and when WARM_DONE left ("ukvwarmd").
_WARM_TIMING = os.environ.get("UNIFIED_KV_WARM_TIMING") == "1"
_PAGE_HASH = os.environ.get("UNIFIED_KV_PAGE_HASH") == "1"
_PAGE_HASH_ALL = os.environ.get("UNIFIED_KV_PAGE_HASH_ALL") == "1"
# Descriptors per posted piece of a static warm READ (0 = one post). Posting
# blocks the model thread ~10us per descriptor, so the rest of a large READ is
# posted where the thread waits for the other pipeline stage.
_WARM_READ_CHUNK = int(os.environ.get("UNIFIED_KV_WARM_READ_CHUNK", "1024"))
# Host time one pipeline-wait slack point may spend posting further pieces; it
# must stay below the shortest wait (a later stage's input receive, ~11 ms on
# DeepSeek V4 PP2 decode). At least one piece is posted per slack point.
_WARM_SLACK_BUDGET_MS = float(os.environ.get("UNIFIED_KV_WARM_SLACK_BUDGET_MS", "10"))
# Pieces posted per slack point at most. A burst of many small transfers posted
# while NIXL's UCX threads progress the same worker crashed in ucp_worker_arm
# (UNIFIED_KV_WARM_READ_CHUNK=16 with the budget above: ~100 handles per wait).
_WARM_SLACK_MAX_PIECES = int(os.environ.get("UNIFIED_KV_WARM_SLACK_MAX_PIECES", "2"))
# When 1, full/window multi-layer KV groups whose local & remote packed strides
# and per-layer byte offsets match transfer as 1 whole-frame descriptor per
# block (cutting Group 0's 31x descriptor explosion + 17x SWA/compressor fan-out).
_WARM_WHOLE_FRAME_GROUPS = (
    os.environ.get("UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS", "0") == "1"
)
# Whole-frame Group 0 entries move an entire packed block (~157 KB) per id;
# chunk them independently so each posted piece stays small and never starves
# concurrent peer-fetch traffic on the shared NVLink link.
_WARM_FRAME_CHUNK = int(os.environ.get("UNIFIED_KV_WARM_FRAME_CHUNK", "0"))
_WARM_MAX_INFLIGHT_HANDLES = int(
    os.environ.get("UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES", "0")
)
# Offload static warm READ make_prepped_xfer / transfer / check_xfer_state polling
# onto a dedicated background thread so the decode model thread pays O(1) < 30 us.
_NIXL_BG_PULL_THREAD = os.environ.get("UNIFIED_KV_NIXL_BG_PULL_THREAD", "0") == "1"
# Offload static warm descriptor construction & C4A swap-ready polling onto
# _NixlWarmPullThread so start_load_kv on the decode model thread is O(1).
_NIXL_BG_BUILD_DESCS = os.environ.get("UNIFIED_KV_NIXL_BG_BUILD_DESCS", "0") == "1"
# Continuously poll OOB ukv_import NIXL READs in a background thread on
# producer workers so cross-node imports advance & emit LOAD_DONE mid-forward.
_OOB_BG_POLL = os.environ.get("UNIFIED_KV_OOB_BG_POLL", "1") == "1"


class _NixlWarmPullThread:
    """Single-owner background driver for static warm NIXL READ transfers.

    All ``nixl_wrapper`` operations are serialized through ``worker._nixl_lock``
    so concurrent ``ucp_worker_arm`` / ``make_prepped_xfer`` races never occur,
    while the decode model thread merely enqueues precomputed descriptor lists
    and drains completed ``req_id`` entries in O(1) time.
    """

    def __init__(self, worker: "NixlPullConnectorWorker") -> None:
        self._worker = worker
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._done: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._cancel_lock = threading.Lock()
        self._cancelled: set[str] = set()
        self._wake = threading.Event()
        self._stop = False
        self._started_cuda = False
        self._thread = threading.Thread(
            target=self._run,
            name="vllm-nixl-warm-pull",
            daemon=True,
        )
        self._thread.start()

    def submit_pieces(
        self,
        req_id: str,
        pieces: deque[tuple[int, int, list[int], list[int]]],
        *,
        final: bool = True,
    ) -> None:
        with self._cancel_lock:
            self._cancelled.discard(req_id)
        self._queue.put(("pieces", req_id, pieces, final))
        self._wake.set()

    def submit_build(
        self,
        req_id: str,
        meta: ReqMeta,
        engine_id: str,
        remote_rank: int,
        local_handle: int,
        remote_handle: int,
        remote_regions: dict[str, Any],
    ) -> None:
        with self._cancel_lock:
            self._cancelled.discard(req_id)
        self._queue.put(
            (
                "build",
                req_id,
                meta,
                engine_id,
                remote_rank,
                local_handle,
                remote_handle,
                remote_regions,
            )
        )
        self._wake.set()

    def submit(
        self,
        req_id: str,
        local_handle: int,
        local_ids: list[int],
        remote_handle: int,
        remote_ids: list[int],
        *,
        final: bool = True,
    ) -> None:
        chunk = _WARM_READ_CHUNK
        if 0 < chunk < len(local_ids):
            pieces: deque[tuple[int, int, list[int], list[int]]] = deque(
                (
                    local_handle,
                    remote_handle,
                    local_ids[s : s + chunk],
                    remote_ids[s : s + chunk],
                )
                for s in range(0, len(local_ids), chunk)
            )
        else:
            pieces = deque([(local_handle, remote_handle, local_ids, remote_ids)])
        self.submit_pieces(req_id, pieces, final=final)

    def cancel(self, req_id: str) -> None:
        with self._cancel_lock:
            self._cancelled.add(req_id)
        self._wake.set()

    def pop_done(self) -> set[str]:
        out: set[str] = set()
        while True:
            try:
                out.add(self._done.get_nowait())
            except queue.Empty:
                break
        return out

    def shutdown(self) -> None:
        self._stop = True
        self._queue.put(None)
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _is_cancelled(self, req_id: str) -> bool:
        with self._cancel_lock:
            return req_id in self._cancelled

    def _clear_cancelled(self, req_id: str) -> None:
        with self._cancel_lock:
            self._cancelled.discard(req_id)

    def _release_handles(self, handles: list[int]) -> None:
        if not handles:
            return
        worker = self._worker
        lock = getattr(worker, "_nixl_lock", None) or nullcontext()
        for h in handles:
            try:
                with lock:
                    worker.nixl_wrapper.release_xfer_handle(h)
            except Exception:
                logger.debug("Failed to release warm xfer handle", exc_info=True)

    def _run(self) -> None:
        worker = self._worker
        pending_pieces: dict[str, deque[tuple[int, int, list[int], list[int]]]] = {}
        active_handles: dict[str, list[int]] = {}
        awaiting_more: set[str] = set()
        deferred_c4a: dict[str, tuple[str, int, int, deque, float]] = {}
        total_inflight = 0

        while not self._stop:
            # 1. Drain newly submitted warm READ / descriptor-build tasks
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._stop = True
                    break
                if not self._started_cuda and not getattr(
                    worker, "use_host_buffer", False
                ):
                    if torch.cuda.is_available():
                        torch.cuda.set_device(getattr(worker, "device_id", 0))
                    self._started_cuda = True

                kind = item[0]
                req_id = item[1]
                if self._is_cancelled(req_id):
                    pending_pieces.pop(req_id, None)
                    deferred_c4a.pop(req_id, None)
                    prev_h = active_handles.pop(req_id, [])
                    total_inflight = max(0, total_inflight - len(prev_h))
                    self._release_handles(prev_h)
                    awaiting_more.discard(req_id)
                    self._clear_cancelled(req_id)
                    continue

                if kind == "build":
                    (
                        _,
                        _,
                        meta,
                        engine_id,
                        remote_rank,
                        local_h,
                        remote_h,
                        remote_regions,
                    ) = item
                    try:
                        (
                            immediate_pieces,
                            c4a_pieces,
                            c4a_must_wait,
                            pfid,
                        ) = worker._build_static_warm_pieces(
                            req_id,
                            meta,
                            engine_id,
                            remote_rank,
                            local_h,
                            remote_h,
                            remote_regions,
                        )
                    except Exception as exc:
                        worker._log_failure(
                            failure_type="transfer_setup_failed",
                            msg="Marking blocks as invalid",
                            req_id=req_id,
                            error=exc,
                        )
                        worker._handle_failed_transfer(req_id, None)
                        continue
                    if not immediate_pieces and not c4a_pieces:
                        self._done.put(req_id)
                        continue
                    if c4a_must_wait:
                        deferred_c4a[req_id] = (
                            engine_id,
                            remote_rank,
                            pfid,
                            c4a_pieces,
                            time.monotonic() + 60.0,
                        )
                        awaiting_more.add(req_id)
                        if immediate_pieces:
                            pending_pieces[req_id] = immediate_pieces
                            active_handles.setdefault(req_id, [])
                    else:
                        immediate_pieces.extend(c4a_pieces)
                        pending_pieces[req_id] = immediate_pieces
                        active_handles.setdefault(req_id, [])
                    continue

                _, _, pieces, final = item
                if not final:
                    awaiting_more.add(req_id)
                else:
                    awaiting_more.discard(req_id)
                if pieces:
                    if req_id in pending_pieces:
                        pending_pieces[req_id].extend(pieces)
                    else:
                        pending_pieces[req_id] = pieces
                    active_handles.setdefault(req_id, [])
                elif (
                    req_id not in pending_pieces
                    and not active_handles.get(req_id)
                    and req_id not in awaiting_more
                ):
                    active_handles.pop(req_id, None)
                    self._done.put(req_id)

            if self._stop:
                break

            # 1b. Promote deferred C4A partial pieces once producer swap completes
            if deferred_c4a:
                now_mono = time.monotonic()
                for req_id, (
                    eng_id,
                    rem_rank,
                    pfid,
                    c4a_p,
                    dl,
                ) in list(deferred_c4a.items()):
                    if self._is_cancelled(req_id):
                        del deferred_c4a[req_id]
                        continue
                    if worker._is_producer_c4a_swap_ready(eng_id, rem_rank, pfid):
                        del deferred_c4a[req_id]
                        awaiting_more.discard(req_id)
                        if c4a_p:
                            if req_id in pending_pieces:
                                pending_pieces[req_id].extend(c4a_p)
                            else:
                                pending_pieces[req_id] = c4a_p
                            active_handles.setdefault(req_id, [])
                        elif req_id not in pending_pieces and not active_handles.get(
                            req_id
                        ):
                            active_handles.pop(req_id, None)
                            self._done.put(req_id)
                    elif now_mono >= dl:
                        del deferred_c4a[req_id]
                        awaiting_more.discard(req_id)
                        pending_pieces.pop(req_id, None)
                        prev_h = active_handles.pop(req_id, [])
                        total_inflight = max(0, total_inflight - len(prev_h))
                        self._release_handles(prev_h)
                        worker._log_failure(
                            failure_type="c4a_swap_timeout",
                            msg=(
                                f"Timed out waiting for producer C4A swap (pfid={pfid})"
                            ),
                            req_id=req_id,
                        )
                        worker._handle_failed_transfer(req_id, None)

            # 2. Prune cancelled requests before polling/posting
            for req_id in list(
                set(pending_pieces)
                | set(active_handles)
                | awaiting_more
                | set(deferred_c4a)
            ):
                if self._is_cancelled(req_id):
                    pending_pieces.pop(req_id, None)
                    deferred_c4a.pop(req_id, None)
                    handles = active_handles.pop(req_id, [])
                    awaiting_more.discard(req_id)
                    total_inflight = max(0, total_inflight - len(handles))
                    self._release_handles(handles)
                    self._clear_cancelled(req_id)

            # 3. Poll in-flight handles first to free inflight slots promptly
            lock = getattr(worker, "_nixl_lock", None) or nullcontext()
            for req_id, handles in list(active_handles.items()):
                still_proc: list[int] = []
                failed = False
                for handle in handles:
                    try:
                        with lock:
                            state = worker.nixl_wrapper.check_xfer_state(handle)
                            if state == "DONE":
                                res = worker.nixl_wrapper.get_xfer_telemetry(handle)
                                worker.xfer_stats.record_transfer(res)
                                worker.nixl_wrapper.release_xfer_handle(handle)
                                total_inflight = max(0, total_inflight - 1)
                                continue
                        if state == "PROC":
                            still_proc.append(handle)
                        else:
                            worker._log_failure(
                                failure_type="transfer_failed",
                                msg="Marking blocks as invalid",
                                req_id=req_id,
                                xfer_state=state,
                            )
                            total_inflight = max(0, total_inflight - 1)
                            worker._handle_failed_transfer(req_id, handle)
                            failed = True
                    except Exception as exc:
                        worker._log_failure(
                            failure_type="transfer_exception",
                            msg="Marking blocks as invalid",
                            req_id=req_id,
                            error=exc,
                        )
                        total_inflight = max(0, total_inflight - 1)
                        worker._handle_failed_transfer(req_id, handle)
                        failed = True

                if failed:
                    pending_pieces.pop(req_id, None)
                    deferred_c4a.pop(req_id, None)
                    active_handles.pop(req_id, None)
                    awaiting_more.discard(req_id)
                    total_inflight = max(0, total_inflight - len(still_proc))
                    self._release_handles(still_proc)
                    continue

                if still_proc:
                    active_handles[req_id] = still_proc
                elif req_id not in pending_pieces and req_id not in awaiting_more:
                    del active_handles[req_id]
                    self._done.put(req_id)
                else:
                    active_handles[req_id] = []

            # 4. Post pending pieces up to max_inflight
            max_inflight = (
                _WARM_MAX_INFLIGHT_HANDLES if _WARM_MAX_INFLIGHT_HANDLES > 0 else 4
            )
            while pending_pieces and total_inflight < max_inflight:
                req_id = next(iter(pending_pieces))
                if self._is_cancelled(req_id):
                    pending_pieces.pop(req_id, None)
                    handles = active_handles.pop(req_id, [])
                    awaiting_more.discard(req_id)
                    total_inflight = max(0, total_inflight - len(handles))
                    self._release_handles(handles)
                    self._clear_cancelled(req_id)
                    continue
                pieces = pending_pieces[req_id]
                local_h, remote_h, l_ids, r_ids = pieces.popleft()
                if not pieces:
                    del pending_pieces[req_id]
                try:
                    with lock:
                        handle = worker.nixl_wrapper.make_prepped_xfer(
                            "READ",
                            local_h,
                            l_ids,
                            remote_h,
                            r_ids,
                            notif_msg="",
                        )
                        worker.nixl_wrapper.transfer(handle)
                except Exception as exc:
                    worker._log_failure(
                        failure_type="transfer_exception",
                        msg="Marking blocks as invalid",
                        req_id=req_id,
                        error=exc,
                    )
                    pending_pieces.pop(req_id, None)
                    prev = active_handles.pop(req_id, [])
                    awaiting_more.discard(req_id)
                    total_inflight = max(0, total_inflight - len(prev))
                    self._release_handles(prev)
                    worker._handle_failed_transfer(req_id, None)
                    continue
                active_handles.setdefault(req_id, []).append(handle)
                total_inflight += 1

            # 5. Wait cleanly when idle or briefly yield while transfers progress
            if not pending_pieces and not active_handles and not deferred_c4a:
                self._wake.clear()
                if self._queue.empty() and not self._stop:
                    self._wake.wait(timeout=0.05)
            else:
                self._wake.wait(timeout=0.00005)
                self._wake.clear()

        # Teardown any remaining handles on shutdown
        for handles in active_handles.values():
            self._release_handles(handles)
        active_handles.clear()
        pending_pieces.clear()
        deferred_c4a.clear()
        awaiting_more.clear()


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    # Static warm READ pieces not posted yet, per request in arrival order:
    # deque of (local handle, remote handle, local ids, remote ids) or legacy
    # (local handle, remote handle, deque[(local ids, remote ids), ...]).
    _pending_warm_posts: dict[str, deque | tuple[int, int, deque]] | None = None
    _bg_warm_pull: _NixlWarmPullThread | None = None
    _bg_warm_inflight: set[str] | None = None
    _oob_import_inflight: set[str] | None = None
    _oob_poll_thread: threading.Thread | None = None
    _oob_state_lock: Any = nullcontext()
    _c4a_shm_lock: Any = nullcontext()
    # Deferred C4A partial warm READ pieces awaiting producer GPU swap ready:
    # req_id -> (engine_id, remote_rank, prefill_request_id, deque[piece], deadline).
    _pending_c4a_swap_reads: dict[str, tuple[str, int, int, deque, float]] | None = None
    _producer_c4a_swap_shms: dict[tuple[str, int, int], Any] | None = None
    # Requests whose reads finished, seen between step boundaries.
    _polled_notified_req_ids: frozenset[str] = frozenset()
    _warm_posted_since_load = False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Initial warm-transfer metadata is short-lived. Partial-residency
        # requests retain this immutable full producer directory for demand
        # fetches until decode completion or abort.
        self._demand_fetch_requests: dict[str, ReqMeta] = {}
        self._demand_terminal_pending: set[str] = set()
        self._demand_terminal_notified: dict[str, set[int]] = {}
        self._demand_terminal_deadlines: dict[str, float] = {}
        # Requests whose expired terminal hold has already been reported, so
        # the per-step retry does not repeat the same error every step.
        self._demand_terminal_drain_reported: set[str] = set()
        self._demand_terminal_timeout_s = float(
            self.kv_transfer_config.get_from_extra_config(
                "unified_kv_terminal_timeout_s", 30.0
            )
        )
        # READs can retire before their peer-fetch owner binding is acknowledged.
        self._pending_owner_recvs: dict[str, float] = {}
        self._pending_warm_releases: dict[str, dict[str, object]] = {}
        self._warm_release_sent: set[str] = set()
        # UNIFIED_KV_WARM_TIMING: request -> [READ posted, READ done] wall times.
        self._warm_timing: dict[str, list[float]] = {}
        # Requests whose warm ACK lost the archive-ownership contest. Sticky, so
        # a retried ACK cannot silently drop their payload and pins.
        self._warm_ack_owner_conflicts: set[str] = set()
        from vllm.v1.unified_kv.config import get_unified_kv_config

        unified_kv_config = get_unified_kv_config()
        self._unified_kv_demand_enabled = unified_kv_config.split_attention_enabled
        self._unified_kv_conserve_pool = unified_kv_config.conserve_pool
        if _POLL_NOTIFS_WHILE_BUSY and unified_kv_config.role == "producer":
            # A later pipeline stage also handles them before it launches the
            # step, not only once it waits for the device.
            register_host_slack_task(self._stash_new_notifs_if_registered)
        self._active_demand_fetch_handles: set[int] = set()
        # §9: the GPU-driven miss-page path needs a negotiation before it can be
        # used at all, and this worker may play either side of it. Hosting a copy
        # engine for a peer does not depend on this worker's own residency mode,
        # so the producer role is gated on the flag alone.
        self._peer_fetch_negotiator: PeerFetchNegotiator | None = None
        # (engine_id, host, port, tp_size) of the producer being paired, so the
        # registration can be retried every step until READY/REJECT.
        self._peer_fetch_pending_producer: tuple | None = None
        if unified_kv_config.peer_fetch_enabled:
            self._peer_fetch_negotiator = PeerFetchNegotiator(self)
        self._archive = None
        self._archive_mirrors = {}
        self._archive_peer_versions = {}
        self._archive_peer_restore = {}
        self._archive_pending_offers = {}
        self._archive_cancelled_pending = {}
        self._archive_frozen_requests = {}
        self._archive_local_retired = {}
        self._archive_local_finished = set()
        # Only generated-token archives plan from a mirror of the producer
        # rows. A registered mirror makes every writeback retire by replaying
        # its remaps, so restore-only consumers must not create any.
        self._archive_tracks_sources = unified_kv_config.archive_enabled
        if unified_kv_config.archive_transport_enabled:
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_worker import (  # noqa: E501
                NixlArchiveWorker,
            )

            self._archive = NixlArchiveWorker(self)
        self._oob_import_lock = threading.Lock()
        self._oob_state_lock = threading.RLock()
        self._c4a_shm_lock = threading.Lock()
        self._oob_wake_event = threading.Event()
        self._oob_poll_stop = False
        self._oob_poll_thread = None
        self._oob_import_recv_queue: deque[NixlConnectorMetadata] = deque()
        self._oob_send_leases: list[tuple[dict[str, float], tuple[str, ...]]] = []
        self._oob_import_inflight: set[str] = set()
        self._oob_cmd_subscriber: Any = None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        super().register_kv_caches(kv_caches)
        from vllm.v1.unified_kv import ctrl_channel
        from vllm.v1.unified_kv.config import get_unified_kv_config

        cfg = get_unified_kv_config()
        if cfg.role == "producer" and ctrl_channel.cmd_channel_enabled():
            ctrl_channel.init_sender(self.vllm_config)
            self._oob_cmd_subscriber = ctrl_channel.CommandSubscriber(
                ctrl_channel.cmd_channel_address(self.vllm_config),
                self._handle_oob_nixl_command,
                topics=(
                    ctrl_channel.CMD_NIXL_IMPORT_READS,
                    ctrl_channel.CMD_PEER_FETCH_INSTALLS,
                ),
            )
            if _OOB_BG_POLL:
                self._oob_poll_stop = False
                self._oob_poll_thread = threading.Thread(
                    target=self._run_oob_poll_loop,
                    name=f"vllm-oob-nixl-import-{self.tp_rank}",
                    daemon=True,
                )
                self._oob_poll_thread.start()
            else:
                register_host_slack_task(self._poll_oob_nixl_imports)

    def _run_oob_poll_loop(self) -> None:
        started_cuda = False
        while not self._oob_poll_stop:
            has_work = bool(
                self._oob_import_recv_queue
                or self._oob_send_leases
                or self._oob_import_inflight
                or not self._ready_requests.empty()
            )
            if has_work:
                if not started_cuda and not getattr(self, "use_host_buffer", False):
                    if torch.cuda.is_available():
                        torch.cuda.set_device(getattr(self, "device_id", 0))
                    started_cuda = True
                try:
                    self._poll_oob_nixl_imports()
                except Exception:
                    logger.exception("Background OOB NIXL import poll failed")
            if (
                not self._oob_import_recv_queue
                and not self._oob_send_leases
                and not self._oob_import_inflight
                and self._ready_requests.empty()
            ):
                self._oob_wake_event.clear()
                if (
                    not self._oob_import_recv_queue
                    and not self._oob_send_leases
                    and not self._oob_poll_stop
                ):
                    self._oob_wake_event.wait(timeout=0.02)
            else:
                self._oob_wake_event.wait(timeout=0.0005)
                self._oob_wake_event.clear()

    def _handle_oob_nixl_command(self, kind: str, payload: Any) -> None:
        from vllm.v1.unified_kv import ctrl_channel

        if kind == ctrl_channel.CMD_NIXL_IMPORT_READS:
            items: list[NixlConnectorMetadata] = []
            if isinstance(payload, tuple):
                for child in payload:
                    if isinstance(child, NixlConnectorMetadata):
                        items.append(child)
            elif isinstance(payload, NixlConnectorMetadata):
                items.append(payload)
            if items:
                with self._oob_import_lock:
                    self._oob_import_recv_queue.extend(items)
                self._oob_wake_event.set()
            return
        if kind == ctrl_channel.CMD_PEER_FETCH_INSTALLS:
            batch_id, installs, export_holds, send_leases, lease_exempt = payload
            negotiator = self._peer_fetch_negotiator
            if negotiator is not None and (installs or export_holds):
                negotiator.apply_page_table_updates(installs, (), export_holds)
            if send_leases or lease_exempt:
                with self._oob_import_lock:
                    self._oob_send_leases.append((send_leases, lease_exempt))
                self._oob_wake_event.set()
            ctrl_channel.init_sender(self.vllm_config)
            ctrl_channel.send_peer_fetch_install_ack(
                int(batch_id),
                rank=unified_kv_worker_rank(self),
                world=unified_kv_world_size(self),
            )
            return

    def _drain_oob_nixl_queues(self) -> None:
        with self._oob_import_lock:
            if not self._oob_import_recv_queue and not self._oob_send_leases:
                pending_metas: list[NixlConnectorMetadata] = []
                pending_leases: list[tuple[dict[str, float], tuple[str, ...]]] = []
            else:
                pending_metas = list(self._oob_import_recv_queue)
                self._oob_import_recv_queue.clear()
                pending_leases = list(self._oob_send_leases)
                self._oob_send_leases.clear()

        for send_leases, lease_exempt in pending_leases:
            if lease_exempt:
                self._unified_kv_lease_exempt = set(lease_exempt)
            for req_id, exp in send_leases.items():
                self._reqs_to_process.add(req_id)
                self._reqs_to_send[req_id] = exp

        for oob_meta in pending_metas:
            for req_id in oob_meta.reqs_in_batch:
                self._reqs_to_process.add(req_id)
            for req_id, meta in oob_meta.reqs_to_recv.items():
                if (
                    req_id in self._recving_metadata
                    or req_id in self._recving_transfers
                ):
                    continue
                meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                    meta.local_block_ids
                )
                assert meta.remote is not None
                remote_engine_id = meta.remote.engine_id
                self._recving_metadata[req_id] = meta
                self._oob_import_inflight.add(req_id)
                local_layout = (
                    pipeline_stage(self)[1],
                    getattr(self, "pp_layer_split", ""),
                )
                if (meta.pp_size, meta.pp_layer_split) != local_layout:
                    self._log_failure(
                        failure_type="pipeline_layout_mismatch",
                        req_id=req_id,
                        msg=(
                            f"producer (pp_size, layer split)="
                            f"{(meta.pp_size, meta.pp_layer_split)}, local "
                            f"{local_layout}"
                        ),
                        meta=meta,
                    )
                    self._handle_failed_transfer(req_id, None)
                    continue
                if remote_engine_id not in self._remote_agents:
                    with self._handshake_lock:
                        if remote_engine_id not in self._remote_agents:
                            self._background_nixl_handshake(
                                req_id, remote_engine_id, meta
                            )
                            continue
                self._read_blocks_for_req(req_id, meta)

        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

    def _poll_oob_nixl_imports(self) -> None:
        if (
            not self._oob_import_recv_queue
            and not self._oob_send_leases
            and not self._oob_import_inflight
            and self._ready_requests.empty()
        ):
            return
        with self._oob_state_lock:
            self._drain_oob_nixl_queues()
            if not self._oob_import_inflight:
                return
            from vllm.v1.unified_kv import ctrl_channel

            for req_id in list(self._oob_import_inflight):
                if req_id not in self._recving_transfers:
                    # Still waiting on background NIXL handshake unless failed.
                    if req_id not in self._recving_metadata:
                        self._oob_import_inflight.discard(req_id)
                    continue
                handles = self._recving_transfers[req_id]
                in_progress: list[int] = []
                failed = False
                for handle in handles:
                    try:
                        with self._nixl_lock:
                            xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                            if xfer_state == "DONE":
                                res = self.nixl_wrapper.get_xfer_telemetry(handle)
                                self.xfer_stats.record_transfer(res)
                                self.nixl_wrapper.release_xfer_handle(handle)
                                continue
                        if xfer_state == "PROC":
                            in_progress.append(handle)
                        else:
                            failed = True
                            self._log_failure(
                                failure_type="transfer_failed",
                                msg="Marking blocks as invalid",
                                req_id=req_id,
                                xfer_state=xfer_state,
                            )
                            with self._nixl_lock:
                                self.nixl_wrapper.release_xfer_handle(handle)
                            self.xfer_stats.record_failed_transfer()
                    except Exception as e:
                        failed = True
                        self._log_failure(
                            failure_type="transfer_exception",
                            msg="Marking blocks as invalid",
                            req_id=req_id,
                            error=e,
                        )
                        with self._nixl_lock:
                            self.nixl_wrapper.release_xfer_handle(handle)
                        self.xfer_stats.record_failed_transfer()
                if in_progress:
                    self._recving_transfers[req_id] = in_progress
                    continue
                del self._recving_transfers[req_id]
                self._recving_metadata.pop(req_id, None)
                self._oob_import_inflight.discard(req_id)
                if ctrl_channel.ENABLED:
                    ctrl_channel.init_sender(self.vllm_config)
                    ctrl_channel.send_load_done(
                        req_id,
                        rank=unified_kv_worker_rank(self),
                        world=unified_kv_world_size(self),
                        invalid_block_ids=(-1,) if failed else (),
                    )

    def poll_late_recv(self, wait_s: float = 0.0) -> tuple[set[str], set[int]]:
        """Poll in-flight NIXL receives on empty producer steps without consuming
        send-completion notifications (which belong exclusively to get_finished)."""
        with self._oob_state_lock:
            self._drain_oob_nixl_queues()
            if not self._recving_transfers and not self._oob_import_inflight:
                return set(), set()
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            self._poll_oob_nixl_imports()
            with self._oob_state_lock:
                if not self._recving_transfers and not self._oob_import_inflight:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.001)
        with self._oob_state_lock:
            done_recving = self._pop_done_transfers(self._recving_transfers)
            failed_recv_reqs: set[str] = set()
            while not self._failed_recv_reqs.empty():
                try:
                    failed_recv_reqs.add(self._failed_recv_reqs.get_nowait())
                except Exception:
                    break
            done_recving.update(failed_recv_reqs)
            if self._bg_warm_inflight and failed_recv_reqs:
                for req_id in list(failed_recv_reqs & self._bg_warm_inflight):
                    self._bg_warm_inflight.discard(req_id)
                    if self._bg_warm_pull is not None:
                        self._bg_warm_pull.cancel(req_id)
                    self._recving_transfers.pop(req_id, None)
            for req_id in done_recving:
                self._recving_metadata.pop(req_id, None)
            done_recving = self._filter_finished_recving(
                done_recving, failed_recv_reqs, set()
            )
            return done_recving, self.get_block_ids_with_load_errors()

    def _track_archive_source(self, req_id: str, meta: ReqMeta) -> None:
        if (
            self._archive is None
            or meta.remote is None
            or not getattr(self, "_archive_tracks_sources", True)
        ):
            return
        from vllm.v1.unified_kv.archive import ArchiveSourceMirror
        from vllm.v1.unified_kv.replacement import register_archive_source

        rows = meta.remote.block_ids
        groups = self.kv_cache_config.kv_cache_groups
        if len(rows) != len(groups):
            return
        mirror = ArchiveSourceMirror(
            request_generation=meta.local_request_generation,
            handoff_epoch=meta.handoff_epoch,
            producer_pages_by_layer={
                layer: tuple(rows[index])
                for index, group in enumerate(groups)
                for layer in group.layer_names
            },
            conserve_pool=self._unified_kv_conserve_pool,
        )
        self._archive_mirrors[req_id] = mirror
        register_archive_source(req_id, mirror)

    def prepare_unified_kv_archives(self, metadata, snapshot) -> None:
        if self._archive is None:
            return
        commands = getattr(metadata, "unified_kv_archive_commands", ())
        freezes = [command for command in commands if command["kind"] == "freeze"]
        if not freezes:
            return
        from dataclasses import fields

        from vllm.v1.unified_kv.archive import (
            ArchiveGroupSpec,
            ArchivePlan,
            plan_archive_pages,
        )
        from vllm.v1.unified_kv.staging_provider import drain_archive_remaps

        # The model runner has already joined admission/patch workers. This
        # final drain patches their last remaps before any CPU row is removed.
        drain_archive_remaps(wait=True)
        for command in freezes:
            archive_id, req_id = command["archive_id"], command["request_id"]
            self._archive_frozen_requests[archive_id] = req_id
            spec = command["spec"]
            try:
                # A restore needs no provenance: the producer plans from its
                # own engine rows and this rank only offers what it holds.
                restore = spec.get("kind") == "restore"
                mirror = self._archive_mirrors.get(req_id)
                if not restore:
                    if mirror is None:
                        raise ValueError(
                            "archive source provenance is unavailable: missing"
                        )
                    if not mirror.valid:
                        raise ValueError(
                            "archive source provenance is unavailable: "
                            f"{mirror.invalid_reason}"
                        )
                    if (
                        mirror.request_generation != spec["consumer_generation"]
                        or mirror.handoff_epoch != spec["handoff_epoch"]
                    ):
                        raise ValueError(
                            "archive source provenance is unavailable: identity "
                            f"mismatch mirror={mirror.request_generation}/"
                            f"{mirror.handoff_epoch} request="
                            f"{spec['consumer_generation']}/{spec['handoff_epoch']}"
                        )
                if (
                    self._archive_peer_versions.get(spec["producer_engine_id"], {}).get(
                        self.tp_rank
                    )
                    != 1
                ):
                    raise ValueError("producer does not support archive protocol")
                captured = snapshot(req_id)
                if captured is None or captured[0] != spec["consumer_generation"]:
                    raise ValueError("archive worker generation is stale")
                if restore:
                    plan = self._plan_unified_kv_restore(spec, captured[1])
                    plan.validate()
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream())
                    self._archive_pending_offers[archive_id] = (plan, ready)
                    continue
                rows = [list(row) for row in captured[1]]
                groups = tuple(ArchiveGroupSpec(**group) for group in spec["groups"])
                scheduler_rows = spec["scheduler_blocks"]
                if len(rows) != len(scheduler_rows):
                    raise ValueError("archive block table geometry changed")
                for group in groups:
                    if group.sliding_window is not None:
                        # Window blocks may have been freed on the scheduler
                        # before its finished notification reached this row.
                        live = scheduler_rows[group.group_id]
                        row = rows[group.group_id]
                        rows[group.group_id] = [
                            block if index < len(live) and live[index] == block else 0
                            for index, block in enumerate(row)
                        ]
                diagnostics = {}
                boundary, pages = plan_archive_pages(
                    groups=groups,
                    decode_block_ids_by_group=tuple(tuple(row) for row in rows),
                    producer_block_ids_by_layer=mirror.snapshot(),
                    computed_tokens=spec["computed_tokens"],
                    hash_tokens=len(spec["block_hashes"]) * spec["hash_block_size"],
                    scheduler_block_size=spec["scheduler_block_size"],
                    use_eagle=spec["use_eagle"],
                    min_tokens=spec["num_prompt_tokens"],
                    producer_computed_tokens=spec["producer_computed_tokens"],
                    diagnostics=diagnostics,
                )
                if boundary <= spec["num_prompt_tokens"]:
                    raise ValueError(
                        f"no recoverable generated-token boundary: {diagnostics} "
                        f"computed={spec['computed_tokens']}"
                    )
                values = {
                    item.name: spec[item.name]
                    for item in fields(ArchivePlan)
                    if item.name in spec
                }
                values.update(
                    tp_rank=self.tp_rank,
                    pp_rank=pipeline_stage(self)[0],
                    num_tokens=boundary,
                    token_ids=tuple(spec["token_ids"][:boundary]),
                    block_hashes=tuple(
                        spec["block_hashes"][: boundary // spec["hash_block_size"]]
                    ),
                    pages=pages,
                )
                plan = ArchivePlan(**values)
                plan.validate()
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream())
                self._archive_pending_offers[archive_id] = (plan, ready)
            except (ValueError, KeyError, IndexError, TypeError) as error:
                self._archive.events.append(
                    {
                        "kind": "failed",
                        "archive_id": archive_id,
                        "rank": unified_kv_worker_rank(self),
                        "payload": {
                            "request_id": req_id,
                            "reason": str(error),
                            "quarantined": False,
                        },
                    }
                )

    def _plan_unified_kv_restore(self, spec, decode_rows):
        """Offer every full prompt page this rank holds for the restore layers.

        The producer decides from its engine rows which of these it needs:
        exactly the pages whose rows say the consumer owns them.
        """
        from dataclasses import fields

        from vllm.v1.unified_kv.archive import ArchivePage, ArchivePlan

        if not self._archive_peer_restore.get(spec["producer_engine_id"], {}).get(
            self.tp_rank, False
        ):
            raise ValueError("producer does not support restore")
        group_by_layer = {
            layer_name: group_id
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for layer_name in group.layer_names
        }
        held = [set(row) for row in spec["scheduler_blocks"]]
        pages = []
        pp_rank, pp_size = pipeline_stage(self)
        for layer_name, block_size in spec["restore_layers"].items():
            if pp_size > 1 and layer_name not in group_by_layer:
                # Another pipeline stage's layer: its worker pair restores it.
                continue
            group = group_by_layer[layer_name]
            row = decode_rows[group]
            for page in range(min(spec["num_prompt_tokens"] // block_size, len(row))):
                block = row[page]
                if block <= 0:
                    continue
                # The scheduler keeps exactly these blocks until the restore ends.
                if block not in held[group]:
                    raise ValueError("decode_source_not_held")
                pages.append(ArchivePage(layer_name, page, "decode", block))
        if spec.get("export"):
            pages.extend(
                self._export_offer(
                    spec,
                    decode_rows,
                    held,
                    frozenset(group_by_layer) if pp_size > 1 else None,
                )
            )
        values = {
            item.name: spec[item.name]
            for item in fields(ArchivePlan)
            if item.name in spec
        }
        values.update(tp_rank=self.tp_rank, pp_rank=pp_rank, pages=tuple(pages))
        return ArchivePlan(**values)

    @staticmethod
    def _export_offer(spec, decode_rows, held, stage_layers=None):
        """Pages beyond the restore that an exported prefix may need from here.

        Full-attention prompt pages of layers the restore does not cover (the
        producer may have released them after the handoff), and, for a
        generated boundary, every page past the prompt up to it (window tails
        only for sliding-window groups). Only pages the scheduler still holds
        are offered, and a ``group_layers`` group's only under its first
        layer; the producer judges coverage. With ``stage_layers`` (pipeline
        parallelism) only those layers are offered, a group under its first
        layer among them.
        """
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
        from vllm.v1.unified_kv.archive import ArchivePage

        num_prompt = spec["num_prompt_tokens"]
        boundary = spec["num_tokens"]
        listed_elsewhere = set()
        for group in spec["group_layers"]:
            members = [
                layer
                for layer in group
                if stage_layers is None or layer in stage_layers
            ]
            listed_elsewhere.update(members[1:])
        pages = []
        for group in spec["groups"]:
            group_id, block_size = group["group_id"], group["block_size"]
            window = group["sliding_window"]
            row = decode_rows[group_id]
            ranges = []
            if window is None:
                ranges.append((0, num_prompt // block_size, True))
                ranges.append((num_prompt // block_size, boundary // block_size, False))
            elif boundary > num_prompt:
                end = boundary // block_size
                need = max(
                    1,
                    SlidingWindowManager._contiguous_blocks_for_hit(
                        window, block_size, False
                    ),
                )
                ranges.append((max(0, end - need), end, False))
            for layer_name in group["layer_names"]:
                if layer_name in listed_elsewhere or (
                    stage_layers is not None and layer_name not in stage_layers
                ):
                    continue
                for start, end, prompt_only in ranges:
                    if prompt_only and layer_name in spec["restore_layers"]:
                        continue
                    for page in range(start, min(end, len(row))):
                        block = row[page]
                        if block > 0 and block in held[group_id]:
                            pages.append(ArchivePage(layer_name, page, "decode", block))
        return pages

    def _poll_archives(self) -> None:
        if self._archive is None:
            return
        from vllm.v1.unified_kv.staging_provider import drain_archive_remaps

        # A request an archive holds drained its writebacks at freeze; the
        # rest still decoding retire theirs on their own steps.
        if any(
            not self._archive_holds_request(req_id)
            for req_id in getattr(self, "_demand_terminal_pending", ())
        ):
            drain_archive_remaps()
        for archive_id, (plan, ready) in list(self._archive_pending_offers.items()):
            if ready.query():
                del self._archive_pending_offers[archive_id]
                cancelled = self._archive_cancelled_pending.pop(archive_id, None)
                if cancelled is not None:
                    self._retire_unoffered_archive(archive_id, plan.consumer_request_id)
                else:
                    try:
                        self._archive.offer(plan)
                    except (ValueError, KeyError, TypeError) as error:
                        self._archive.events.append(
                            {
                                "kind": "failed",
                                "archive_id": archive_id,
                                "rank": unified_kv_worker_rank(self),
                                "payload": {
                                    "request_id": plan.consumer_request_id,
                                    "reason": str(error),
                                    "quarantined": False,
                                },
                            }
                        )
        self._archive.poll()

    def _retire_unoffered_archive(self, archive_id: str, req_id: str) -> None:
        if archive_id in self._archive_local_retired:
            return
        self._archive_local_retired[archive_id] = req_id
        self._archive.events.append(
            {
                "kind": "retired",
                "archive_id": archive_id,
                "rank": unified_kv_worker_rank(self),
                "payload": {"request_id": req_id, "committed": False},
            }
        )

    def _archive_holds_request(self, req_id: str) -> bool:
        return getattr(self, "_archive", None) is not None and (
            req_id in self._archive_frozen_requests.values()
            or self._archive.holds_request(req_id)
        )

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        oob_lock = (
            self._oob_state_lock if self._oob_poll_thread is not None else nullcontext()
        )
        with oob_lock:
            self._start_load_kv_locked(metadata)

    def _start_load_kv_locked(self, metadata: NixlConnectorMetadata):
        """
        Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        # Without a pipeline wait to hide behind (or when none came up since
        # the last step), still advance pending warm READs by one piece.
        if self._pending_warm_posts and not self._warm_posted_since_load:
            self._post_warm_piece()
        self._warm_posted_since_load = False
        self._refresh_unified_kv_lease_exempt(metadata)
        archive = getattr(self, "_archive", None)
        if archive is not None:
            from vllm.v1.unified_kv.replacement import release_archive_source

            commands = []
            for command in metadata.unified_kv_archive_commands:
                kind, archive_id = command["kind"], command["archive_id"]
                if kind == "freeze":
                    continue
                if kind == "cancel" and archive_id in self._archive_pending_offers:
                    self._archive_cancelled_pending[archive_id] = command
                    continue
                if kind == "cancel":
                    req_id = self._archive_frozen_requests.get(archive_id)
                    if req_id is not None and not archive.holds_request(req_id):
                        self._retire_unoffered_archive(archive_id, req_id)
                        continue
                if kind == "release":
                    req_id = self._archive_frozen_requests.pop(archive_id, None)
                    if req_id is not None:
                        self._archive_mirrors.pop(req_id, None)
                        release_archive_source(req_id)
                    local_req = self._archive_local_retired.pop(archive_id, None)
                    if local_req is not None:
                        self._archive_local_finished.add(local_req)
                        continue
                commands.append(command)
            archive.start(tuple(commands))
        self._drain_oob_nixl_queues()
        for req_id, meta in metadata.reqs_to_recv.items():
            if getattr(meta, "is_import", False):
                self._oob_import_inflight.add(req_id)
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # always store metadata for failure recovery
            self._recving_metadata[req_id] = meta
            local_layout = (
                pipeline_stage(self)[1],
                getattr(self, "pp_layer_split", ""),
            )
            if (meta.pp_size, meta.pp_layer_split) != local_layout:
                self._log_failure(
                    failure_type="pipeline_layout_mismatch",
                    req_id=req_id,
                    msg=(
                        f"producer (pp_size, layer split)="
                        f"{(meta.pp_size, meta.pp_layer_split)}, local "
                        f"{local_layout}"
                    ),
                    meta=meta,
                )
                self._handle_failed_transfer(req_id, None)
                continue
            if self._unified_kv_demand_enabled:
                if req_id in self._demand_fetch_requests:
                    raise RuntimeError(
                        f"Unified KV NIXL request {req_id!r} was registered twice."
                    )
                self._demand_fetch_requests[req_id] = meta
            if archive is not None:
                self._track_archive_source(req_id, meta)
            if remote_engine_id not in self._remote_agents:
                # Initiate handshake with remote engine to exchange metadata.
                with self._handshake_lock:
                    if remote_engine_id not in self._remote_agents:
                        self._background_nixl_handshake(req_id, remote_engine_id, meta)
                        continue

            # Handshake already completed, start async read xfer.
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            if self._pending_warm_posts:
                self._pending_warm_posts.pop(req_id, None)
            if self._pending_c4a_swap_reads:
                self._pending_c4a_swap_reads.pop(req_id, None)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                self._reqs_to_send[req_id] = expiration_time

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)

        self._step_peer_fetch(metadata)

    def apply_peer_fetch_installs_now(
        self,
        installs: dict[int, BlockIds],
        removals: tuple[int, ...],
        export_holds: dict[int, str] | None = None,
    ) -> None:
        """Eagerly apply producer page-table updates outside the step cadence.

        Called via collective_rpc right after the scheduler queues these
        installs, so the table (and any handoff-export hold on the binding)
        is updated before the corresponding ``prefill_request_id`` can reach
        a consumer.
        """
        negotiator = self._peer_fetch_negotiator
        if negotiator is None:
            return
        negotiator.apply_page_table_updates(installs, removals, export_holds)

    def _step_peer_fetch(self, metadata: NixlConnectorMetadata) -> None:
        """Advance both §9 roles once per step.

        The negotiation is retried from here rather than from a background thread
        because the handshake it depends on is itself established lazily, and
        because a producer's page-table updates arrive on this same cadence.
        """
        negotiator = self._peer_fetch_negotiator
        if negotiator is None:
            return
        # Producer role: apply the rows the scheduler queued before any consumer
        # can name them. A published fetch cannot fall back, so the table must
        # never lag the ids the consumer already holds.
        negotiator.apply_page_table_updates(
            metadata.unified_kv_peer_fetch_installs,
            metadata.unified_kv_peer_fetch_removals,
            metadata.unified_kv_peer_fetch_export_holds,
            metadata.unified_kv_peer_fetch_export_hold_cancels,
        )
        negotiator.check_alive()
        # Consumer role: ask each producer this batch reads from to host an
        # engine. Only one pairing can win; the rest keep the NIXL path.
        session = negotiator.session
        if session is None or session.ready:
            return
        # The producer completes its side of the NIXL handshake asynchronously,
        # so a UKV_GPU_REGISTER sent at handoff can arrive before it can answer
        # (it has no consumer agent to reply to). Retrying only on the handoff
        # step would leave the session permanently not-READY, so remember the
        # producer's address and keep retrying until READY or REJECT; the
        # negotiator rate-limits the resends.
        producer = self._peer_fetch_pending_producer
        for meta in metadata.reqs_to_recv.values():
            if meta.remote is None or meta.remote.prefill_request_id <= 0:
                continue
            producer = (
                meta.remote.engine_id,
                meta.remote.host,
                meta.remote.port,
                meta.tp_size,
            )
            self._peer_fetch_pending_producer = producer
            negotiator.request_registration(*producer)
        if producer is not None:
            negotiator.request_registration(*producer)

    def _can_coalesce_group_as_whole_frames(
        self,
        engine_id: str,
        remote_rank: int,
        group_layer_names: list[str] | tuple[str, ...],
        remote_regions: dict[str, object],
        transfer_mode: str,
    ) -> tuple[int, int] | None:
        """Return ``(local_frame_handle, remote_frame_handle)`` when a multi-layer
        full/window group occupies private whole frames with matching P/D offsets."""
        if (
            not _WARM_WHOLE_FRAME_GROUPS
            or len(group_layer_names) <= 1
            or transfer_mode not in ("full", "window")
            or not self._packed_stride_matches.get(engine_id, False)
        ):
            return None
        local_frame_handle = self.src_xfer_handles_by_block_size.get(self.block_size)
        remote_frame_handle = (self.dst_xfer_side_handles.get(engine_id) or {}).get(
            remote_rank
        )
        if local_frame_handle is None or remote_frame_handle is None:
            return None
        for layer_name in group_layer_names:
            loc = self.local_packed_layer_regions.get(layer_name)
            rem = remote_regions.get(layer_name)
            if (
                loc is None
                or rem is None
                or loc.layer_offset_bytes != rem.layer_offset_bytes
                or loc.frame_stride_bytes != rem.frame_stride_bytes
            ):
                return None
        return local_frame_handle, remote_frame_handle

    def _is_producer_c4a_swap_ready(
        self, engine_id: str, remote_rank: int, prefill_request_id: int
    ) -> bool:
        """Check in O(1) via /dev/shm if producer rank finished C4A swap."""
        if prefill_request_id <= 0:
            return True
        from vllm.v1.unified_kv.c4a_permutation import (
            C4ASwapReadyTable,
            c4a_swap_shm_path,
        )

        pp_rank = pipeline_stage(self)[0]
        key = (engine_id, pp_rank, int(remote_rank))
        with self._c4a_shm_lock:
            shms = self._producer_c4a_swap_shms
            if shms is None:
                shms = self._producer_c4a_swap_shms = {}
            table = shms.get(key)
            if table is None:
                path = c4a_swap_shm_path(engine_id, pp_rank, int(remote_rank))
                try:
                    table = C4ASwapReadyTable(path, create=False)
                except OSError:
                    return False
                shms[key] = table
        return table.is_ready(prefill_request_id)

    def _drain_ready_c4a_swap_reads(self) -> None:
        """Promote C4A partial warm READs whose producer rank finished swapping."""
        if not self._pending_c4a_swap_reads:
            return
        now = time.monotonic()
        for req_id, (
            engine_id,
            remote_rank,
            pfid,
            c4a_pieces,
            deadline,
        ) in list(self._pending_c4a_swap_reads.items()):
            if self._is_producer_c4a_swap_ready(engine_id, remote_rank, pfid):
                del self._pending_c4a_swap_reads[req_id]
                if (
                    self._bg_warm_pull is not None
                    and self._bg_warm_inflight is not None
                    and req_id in self._bg_warm_inflight
                ):
                    self._bg_warm_pull.submit_pieces(req_id, c4a_pieces, final=True)
                    continue
                if not c4a_pieces:
                    continue
                if self._pending_warm_posts is None:
                    self._pending_warm_posts = {}
                existing = self._pending_warm_posts.get(req_id)
                if existing is not None and not isinstance(existing, tuple):
                    existing.extend(c4a_pieces)
                else:
                    self._pending_warm_posts[req_id] = c4a_pieces
                # Post the first C4A piece immediately if no piece is currently
                # queued ahead of this request or no transfer is in flight.
                if not self._recving_transfers.get(req_id):
                    self._post_warm_piece_for_req(req_id)
                else:
                    register_host_slack_task(self._post_warm_slack)
            elif now >= deadline:
                del self._pending_c4a_swap_reads[req_id]
                if (
                    self._bg_warm_inflight is not None
                    and req_id in self._bg_warm_inflight
                ):
                    self._bg_warm_inflight.discard(req_id)
                    if self._bg_warm_pull is not None:
                        self._bg_warm_pull.cancel(req_id)
                    self._recving_transfers.pop(req_id, None)
                self._log_failure(
                    failure_type="c4a_swap_timeout",
                    msg=f"Timed out waiting for producer C4A swap (pfid={pfid})",
                    req_id=req_id,
                )
                self._handle_failed_transfer(req_id, None)

    def _post_warm_piece_for_req(self, req_id: str) -> None:
        """Post one unposted piece specifically for ``req_id``."""
        if not self._pending_warm_posts or req_id not in self._pending_warm_posts:
            return
        entry = self._pending_warm_posts[req_id]
        if isinstance(entry, tuple):
            local_handle, remote_handle, pieces = entry
            local_ids, remote_ids = pieces.popleft()
            if not pieces:
                del self._pending_warm_posts[req_id]
        else:
            local_handle, remote_handle, local_ids, remote_ids = entry.popleft()
            if not entry:
                del self._pending_warm_posts[req_id]
        self._warm_posted_since_load = True
        try:
            with self._nixl_lock:
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_handle,
                    local_ids,
                    remote_handle,
                    remote_ids,
                    notif_msg="",
                )
                self.nixl_wrapper.transfer(handle)
        except Exception as e:
            self._log_failure(
                failure_type="transfer_exception",
                msg="Marking blocks as invalid",
                req_id=req_id,
                error=e,
            )
            self._handle_failed_transfer(req_id, None)
            return
        self._recving_transfers[req_id].append(handle)
        if self._pending_warm_posts or self._pending_c4a_swap_reads:
            register_host_slack_task(self._post_warm_slack)

    def _build_static_warm_pieces(
        self,
        req_id: str,
        meta: ReqMeta,
        engine_id: str,
        remote_rank: int,
        local_handle: int,
        remote_handle: int,
        remote_regions: dict[str, Any],
    ) -> tuple[
        deque[tuple[int, int, list[int], list[int]]],
        deque[tuple[int, int, list[int], list[int]]],
        bool,
        int,
    ]:
        assert meta.remote is not None
        frame_handles: tuple[int, int] | None = None
        local_frame_ids: list[int] = []
        remote_frame_ids: list[int] = []
        local_non_c4a_desc_ids: list[int] = []
        remote_non_c4a_desc_ids: list[int] = []
        local_c4a_desc_ids: list[int] = []
        remote_c4a_desc_ids: list[int] = []
        for transfer in meta.static_warm_transfers:
            group = self.kv_cache_config.kv_cache_groups[transfer.namespace_id]
            if not group.layer_names:
                continue
            wf = self._can_coalesce_group_as_whole_frames(
                engine_id,
                remote_rank,
                group.layer_names,
                remote_regions,
                transfer.transfer_mode,
            )
            if wf is not None:
                frame_handles = wf
                loc0 = self.local_packed_layer_regions[group.layer_names[0]]
                rem0 = remote_regions[group.layer_names[0]]
                src_b = transfer.source_block_ids
                dst_b = transfer.target_block_ids
                if len(src_b) != len(dst_b):
                    raise ValueError("source_block_ids and target_block_ids differ.")
                if len(src_b) >= 64:
                    s_arr = np.asarray(src_b, dtype=np.int64)
                    d_arr = np.asarray(dst_b, dtype=np.int64)
                    if int(s_arr.min()) < 0 or int(s_arr.max()) >= rem0.num_blocks:
                        bad = int(s_arr[(s_arr < 0) | (s_arr >= rem0.num_blocks)][0])
                        raise IndexError(
                            f"Unified KV source block {bad} out of range "
                            f"for group {transfer.namespace_id}."
                        )
                    if int(d_arr.min()) < 0 or int(d_arr.max()) >= loc0.num_blocks:
                        bad = int(d_arr[(d_arr < 0) | (d_arr >= loc0.num_blocks)][0])
                        raise IndexError(
                            f"Unified KV target block {bad} out of range "
                            f"for group {transfer.namespace_id}."
                        )
                    local_frame_ids.extend(d_arr.tolist())
                    remote_frame_ids.extend(s_arr.tolist())
                else:
                    for source_block, target_block in zip(
                        src_b,
                        dst_b,
                        strict=True,
                    ):
                        if not 0 <= source_block < rem0.num_blocks:
                            raise IndexError(
                                f"Unified KV source block {source_block} out of range "
                                f"for group {transfer.namespace_id}."
                            )
                        if not 0 <= target_block < loc0.num_blocks:
                            raise IndexError(
                                f"Unified KV target block {target_block} out of range "
                                f"for group {transfer.namespace_id}."
                            )
                        local_frame_ids.append(target_block)
                        remote_frame_ids.append(source_block)
                continue
            dst_local_descs = (
                local_c4a_desc_ids
                if transfer.transfer_mode == "partial"
                else local_non_c4a_desc_ids
            )
            dst_remote_descs = (
                remote_c4a_desc_ids
                if transfer.transfer_mode == "partial"
                else remote_non_c4a_desc_ids
            )
            src_b = transfer.source_block_ids
            dst_b = transfer.target_block_ids
            if len(src_b) != len(dst_b):
                raise ValueError("source_block_ids and target_block_ids differ.")
            if len(src_b) >= 64:
                s_arr = np.asarray(src_b, dtype=np.int64)
                d_arr = np.asarray(dst_b, dtype=np.int64)
                for layer_name in group.layer_names:
                    local_region = self.local_packed_layer_regions.get(layer_name)
                    remote_region = remote_regions.get(layer_name)
                    if local_region is None or remote_region is None:
                        raise RuntimeError(
                            f"Unified KV NIXL missing packed region for {layer_name!r}."
                        )
                    if (
                        int(s_arr.min()) < 0
                        or int(s_arr.max()) >= remote_region.num_blocks
                    ):
                        bad = int(
                            s_arr[(s_arr < 0) | (s_arr >= remote_region.num_blocks)][0]
                        )
                        raise IndexError(
                            f"Unified KV source block {bad} out of range "
                            f"for {layer_name!r}."
                        )
                    if (
                        int(d_arr.min()) < 0
                        or int(d_arr.max()) >= local_region.num_blocks
                    ):
                        bad = int(
                            d_arr[(d_arr < 0) | (d_arr >= local_region.num_blocks)][0]
                        )
                        raise IndexError(
                            f"Unified KV target block {bad} out of range "
                            f"for {layer_name!r}."
                        )
                    l_base = local_region.region_ordinal * local_region.num_blocks
                    r_base = remote_region.region_ordinal * remote_region.num_blocks
                    dst_local_descs.extend((l_base + d_arr).tolist())
                    dst_remote_descs.extend((r_base + s_arr).tolist())
            else:
                for layer_name in group.layer_names:
                    local_region = self.local_packed_layer_regions.get(layer_name)
                    remote_region = remote_regions.get(layer_name)
                    if local_region is None or remote_region is None:
                        raise RuntimeError(
                            f"Unified KV NIXL missing packed region for {layer_name!r}."
                        )
                    for source_block, target_block in zip(
                        src_b,
                        dst_b,
                        strict=True,
                    ):
                        if not 0 <= source_block < remote_region.num_blocks:
                            raise IndexError(
                                f"Unified KV source block {source_block} out of range "
                                f"for {layer_name!r}."
                            )
                        if not 0 <= target_block < local_region.num_blocks:
                            raise IndexError(
                                f"Unified KV target block {target_block} out of range "
                                f"for {layer_name!r}."
                            )
                        dst_local_descs.append(
                            local_region.region_ordinal * local_region.num_blocks
                            + target_block
                        )
                        dst_remote_descs.append(
                            remote_region.region_ordinal * remote_region.num_blocks
                            + source_block
                        )

        immediate_pieces: deque[tuple[int, int, list[int], list[int]]] = deque()
        c4a_pieces: deque[tuple[int, int, list[int], list[int]]] = deque()
        pfid = int(meta.remote.prefill_request_id)
        if (
            not local_frame_ids
            and not local_non_c4a_desc_ids
            and not local_c4a_desc_ids
        ):
            return immediate_pieces, c4a_pieces, False, pfid

        if _READ_TRACE:
            for transfer in meta.static_warm_transfers:
                logger.info(
                    "ukvread: req=%s group=%s sources=%s",
                    req_id,
                    transfer.namespace_id,
                    sorted(set(transfer.source_block_ids)),
                )
        c4a_must_wait = (
            bool(local_c4a_desc_ids)
            and bool(getattr(meta, "c4a_swap_pending", False))
            and pfid > 0
            and not self._is_producer_c4a_swap_ready(engine_id, remote_rank, pfid)
        )

        chunk = 0 if _PAGE_HASH else _WARM_READ_CHUNK
        f_chunk = 0 if _PAGE_HASH else (_WARM_FRAME_CHUNK or chunk)
        if local_frame_ids and frame_handles is not None:
            fh_l, fh_r = frame_handles
            step = f_chunk if f_chunk > 0 else len(local_frame_ids)
            for start in range(0, len(local_frame_ids), step):
                immediate_pieces.append(
                    (
                        fh_l,
                        fh_r,
                        local_frame_ids[start : start + step],
                        remote_frame_ids[start : start + step],
                    )
                )
        if not c4a_must_wait:
            merged_local = local_non_c4a_desc_ids + local_c4a_desc_ids
            merged_remote = remote_non_c4a_desc_ids + remote_c4a_desc_ids
            if merged_local:
                step = chunk if chunk > 0 else len(merged_local)
                for start in range(0, len(merged_local), step):
                    immediate_pieces.append(
                        (
                            local_handle,
                            remote_handle,
                            merged_local[start : start + step],
                            merged_remote[start : start + step],
                        )
                    )
        else:
            if local_non_c4a_desc_ids:
                step = chunk if chunk > 0 else len(local_non_c4a_desc_ids)
                for start in range(0, len(local_non_c4a_desc_ids), step):
                    immediate_pieces.append(
                        (
                            local_handle,
                            remote_handle,
                            local_non_c4a_desc_ids[start : start + step],
                            remote_non_c4a_desc_ids[start : start + step],
                        )
                    )
            if local_c4a_desc_ids:
                step = chunk if chunk > 0 else len(local_c4a_desc_ids)
                for start in range(0, len(local_c4a_desc_ids), step):
                    c4a_pieces.append(
                        (
                            local_handle,
                            remote_handle,
                            local_c4a_desc_ids[start : start + step],
                            remote_c4a_desc_ids[start : start + step],
                        )
                    )
        return immediate_pieces, c4a_pieces, c4a_must_wait, pfid

    def _read_static_warm_blocks(self, req_id: str, meta: ReqMeta) -> None:
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        if remote_info.remote_tp_size != self.world_size:
            raise RuntimeError(
                "Unified KV NIXL static warm transfer currently requires equal "
                f"P/D TP, got P={remote_info.remote_tp_size}, D={self.world_size}."
            )
        remote_rank = self.tp_rank
        local_handle = self.local_packed_layer_xfer_handle
        remote_handle = self.remote_packed_layer_xfer_handles.get(engine_id, {}).get(
            remote_rank
        )
        remote_regions = self.remote_packed_layer_regions.get(engine_id, {}).get(
            remote_rank
        )
        if local_handle is None or remote_handle is None or remote_regions is None:
            raise RuntimeError(
                "Unified KV NIXL packed layer descriptors are unavailable after "
                "handshake."
            )

        oob_inflight = getattr(self, "_oob_import_inflight", None)
        if (
            _NIXL_BG_PULL_THREAD
            and _NIXL_BG_BUILD_DESCS
            and not _PAGE_HASH
            and (oob_inflight is None or req_id not in oob_inflight)
        ):
            if self._bg_warm_pull is None:
                self._bg_warm_pull = _NixlWarmPullThread(self)
            if self._bg_warm_inflight is None:
                self._bg_warm_inflight = set()
            self._bg_warm_inflight.add(req_id)
            self._recving_transfers.setdefault(req_id, [])
            self._queue_initial_handoff_release(req_id, meta)
            self._bg_warm_pull.submit_build(
                req_id,
                meta,
                engine_id,
                remote_rank,
                local_handle,
                remote_handle,
                remote_regions,
            )
            return

        immediate_pieces, c4a_pieces, c4a_must_wait, pfid = (
            self._build_static_warm_pieces(
                req_id,
                meta,
                engine_id,
                remote_rank,
                local_handle,
                remote_handle,
                remote_regions,
            )
        )
        if not immediate_pieces and not c4a_pieces:
            self._recving_transfers[req_id] = []
            self._queue_initial_handoff_release(req_id, meta)
            return

        if _PAGE_HASH:
            while immediate_pieces:
                lh, rh, lids, rids = immediate_pieces.popleft()
                with self._nixl_lock:
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ", lh, lids, rh, rids, notif_msg=""
                    )
                    self.nixl_wrapper.transfer(handle)
                self._recving_transfers[req_id].append(handle)
                deadline = time.perf_counter() + 30
                while time.perf_counter() < deadline:
                    with self._nixl_lock:
                        st = self.nixl_wrapper.check_xfer_state(handle)
                    if st != "PROC":
                        break
                    time.sleep(0.005)
            if c4a_must_wait:
                swap_deadline = time.perf_counter() + 60.0
                while not self._is_producer_c4a_swap_ready(
                    engine_id, remote_rank, pfid
                ):
                    if time.perf_counter() >= swap_deadline:
                        raise TimeoutError(
                            f"Timed out waiting for producer C4A swap (pfid={pfid})"
                        )
                    time.sleep(0.001)
            while c4a_pieces:
                lh, rh, lids, rids = c4a_pieces.popleft()
                with self._nixl_lock:
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ", lh, lids, rh, rids, notif_msg=""
                    )
                    self.nixl_wrapper.transfer(handle)
                self._recving_transfers[req_id].append(handle)
                deadline = time.perf_counter() + 30
                while time.perf_counter() < deadline:
                    with self._nixl_lock:
                        st = self.nixl_wrapper.check_xfer_state(handle)
                    if st != "PROC":
                        break
                    time.sleep(0.005)
            for transfer in meta.static_warm_transfers:
                group = self.kv_cache_config.kv_cache_groups[transfer.namespace_id]
                if not group.layer_names:
                    # Another pipeline stage holds this group's layers.
                    continue
                layer = sorted(group.layer_names)[0]
                tensor = self.device_kv_caches.get(layer)
                if tensor is None:
                    continue
                count = len(transfer.source_block_ids)
                indices = (
                    range(count)
                    if _PAGE_HASH_ALL
                    else sorted({0, 1, count - 2, count - 1} & set(range(count)))
                )
                for idx in indices:
                    if not 0 <= idx < count:
                        continue
                    src = transfer.source_block_ids[idx]
                    dst = transfer.target_block_ids[idx]
                    logger.info(
                        "ukvhash: req=%s prefill_req=%s group=%d layer=%s "
                        "idx=%d src=%d sha=%s",
                        req_id,
                        meta.remote.prefill_request_id,
                        transfer.namespace_id,
                        layer,
                        idx,
                        src,
                        page_sha256(tensor, int(dst)),
                    )
            self._queue_initial_handoff_release(req_id, meta)
            return

        oob_inflight = getattr(self, "_oob_import_inflight", None)
        if _NIXL_BG_PULL_THREAD and (
            oob_inflight is None or req_id not in oob_inflight
        ):
            if self._bg_warm_pull is None:
                self._bg_warm_pull = _NixlWarmPullThread(self)
            if self._bg_warm_inflight is None:
                self._bg_warm_inflight = set()
            self._bg_warm_inflight.add(req_id)
            self._recving_transfers.setdefault(req_id, [])
            self._queue_initial_handoff_release(req_id, meta)
            if c4a_must_wait:
                if self._pending_c4a_swap_reads is None:
                    self._pending_c4a_swap_reads = {}
                self._pending_c4a_swap_reads[req_id] = (
                    engine_id,
                    remote_rank,
                    pfid,
                    c4a_pieces,
                    time.monotonic() + 60.0,
                )
                register_host_slack_task(self._post_warm_slack)
                self._bg_warm_pull.submit_pieces(req_id, immediate_pieces, final=False)
            else:
                immediate_pieces.extend(c4a_pieces)
                self._bg_warm_pull.submit_pieces(req_id, immediate_pieces, final=True)
            return

        if not c4a_must_wait:
            immediate_pieces.extend(c4a_pieces)
        else:
            if self._pending_c4a_swap_reads is None:
                self._pending_c4a_swap_reads = {}
            self._pending_c4a_swap_reads[req_id] = (
                engine_id,
                remote_rank,
                pfid,
                c4a_pieces,
                time.monotonic() + 60.0,
            )
            register_host_slack_task(self._post_warm_slack)

        if not immediate_pieces:
            # Only C4A partial pieces exist and are waiting on producer swap.
            self._recving_transfers.setdefault(req_id, [])
            self._queue_initial_handoff_release(req_id, meta)
            return

        lh0, rh0, lids0, rids0 = immediate_pieces.popleft()
        if immediate_pieces:
            if self._pending_warm_posts is None:
                self._pending_warm_posts = {}
            self._pending_warm_posts[req_id] = immediate_pieces
            register_host_slack_task(self._post_warm_slack)
        with self._nixl_lock:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                lh0,
                lids0,
                rh0,
                rids0,
                notif_msg="",
            )
            self.nixl_wrapper.transfer(handle)
        self._recving_transfers[req_id].append(handle)
        self._queue_initial_handoff_release(req_id, meta)

    def _post_warm_slack(self) -> None:
        """Post pieces while the next one is predicted to end within budget."""
        if self._pending_c4a_swap_reads:
            self._drain_ready_c4a_swap_reads()
        if not self._pending_warm_posts:
            if not self._pending_c4a_swap_reads:
                unregister_host_slack_task(self._post_warm_slack)
            return
        deadline = time.perf_counter() + _WARM_SLACK_BUDGET_MS / 1e3
        max_inflight = _WARM_MAX_INFLIGHT_HANDLES
        for _ in range(max(_WARM_SLACK_MAX_PIECES, 1)):
            if not self._pending_warm_posts:
                break
            if max_inflight > 0:
                inflight_now = sum(len(hs) for hs in self._recving_transfers.values())
                if inflight_now >= max_inflight:
                    break
            start = time.perf_counter()
            self._post_warm_piece()
            now = time.perf_counter()
            if now + (now - start) > deadline:
                break

    def _post_warm_piece(self) -> None:
        """Post the next unposted piece of the oldest pending static warm READ."""
        if not self._pending_warm_posts:
            return
        req_id = next(iter(self._pending_warm_posts))
        entry = self._pending_warm_posts[req_id]
        if isinstance(entry, tuple):
            local_handle, remote_handle, pieces = entry
            local_ids, remote_ids = pieces.popleft()
            if not pieces:
                del self._pending_warm_posts[req_id]
        else:
            local_handle, remote_handle, local_ids, remote_ids = entry.popleft()
            if not entry:
                del self._pending_warm_posts[req_id]
        self._warm_posted_since_load = True
        try:
            with self._nixl_lock:
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_handle,
                    local_ids,
                    remote_handle,
                    remote_ids,
                    notif_msg="",
                )
                self.nixl_wrapper.transfer(handle)
        except Exception as e:
            self._log_failure(
                failure_type="transfer_exception",
                msg="Marking blocks as invalid",
                req_id=req_id,
                error=e,
            )
            self._handle_failed_transfer(req_id, None)
            return
        self._recving_transfers[req_id].append(handle)

    def _handle_failed_transfer(self, req_id: str, handle: int | None):
        # The scheduler reuses a failed request's blocks; the rest of its READ
        # must not be posted into them.
        if self._pending_warm_posts:
            self._pending_warm_posts.pop(req_id, None)
        if self._pending_c4a_swap_reads:
            self._pending_c4a_swap_reads.pop(req_id, None)
        super()._handle_failed_transfer(req_id, handle)

    def _pop_done_transfers(self, transfers: dict[str, list[int]]) -> set[str]:
        # Posted pieces must still be checked (and DONE handles released) while
        # later pieces wait; otherwise a tiny UNIFIED_KV_WARM_READ_CHUNK leaves
        # hundreds of completed UCX handles live until the last piece posts.
        # The request itself is not done until every piece has been posted and
        # every posted handle has finished.
        if transfers is self._recving_transfers and self._pending_c4a_swap_reads:
            self._drain_ready_c4a_swap_reads()
        done = super()._pop_done_transfers(transfers)
        if transfers is not self._recving_transfers:
            return done
        if self._bg_warm_pull is not None and self._bg_warm_inflight:
            bg_done = self._bg_warm_pull.pop_done()
            for req_id in bg_done:
                if req_id in self._bg_warm_inflight:
                    self._bg_warm_inflight.discard(req_id)
                    transfers.pop(req_id, None)
                    done.add(req_id)
        still_pending: set[str] = set()
        if self._bg_warm_inflight:
            still_pending |= self._bg_warm_inflight
        if self._pending_warm_posts:
            still_pending |= self._pending_warm_posts.keys()
        if self._pending_c4a_swap_reads:
            still_pending |= self._pending_c4a_swap_reads.keys()
        for req_id in list(done):
            if req_id in still_pending or transfers.get(req_id):
                done.discard(req_id)
                transfers.setdefault(req_id, [])
        return done

    def _queue_initial_handoff_release(self, req_id: str, meta: ReqMeta) -> None:
        """Queue producer reclamation after the initial static READ completes."""
        assert meta.remote is not None
        # Initial-transfer completion is independent of replacement
        # conservation. Full/indexer and window pages have no producer-side
        # reader after this READ; CSA warm pages are decode-owned, leaving only
        # the non-resident CSA complement on the producer.
        if meta.remote.prefill_request_id > 0:
            if _WARM_TIMING:
                self._warm_timing[req_id] = [time.time(), 0.0]
            engine_id = meta.remote.engine_id
            sorted_pages_by_group: dict[int, tuple[int, ...]] = {}
            sorted_decode_owned_by_group: dict[int, tuple[int, ...]] = {}
            peer_fetch_enabled = (
                getattr(self, "_peer_fetch_negotiator", None) is not None
            )
            for transfer in meta.static_warm_transfers:
                gid = int(transfer.namespace_id)
                l_pages = (
                    transfer.logical_page_ids
                    if type(transfer.logical_page_ids) is tuple
                    else tuple(transfer.logical_page_ids)
                )
                if transfer.transfer_mode == "partial":
                    if not peer_fetch_enabled:
                        continue
                    prev_owned = sorted_decode_owned_by_group.get(gid)
                    sorted_decode_owned_by_group[gid] = (
                        l_pages
                        if prev_owned is None or prev_owned == l_pages
                        else tuple(sorted(set(prev_owned) | set(l_pages)))
                    )
                prev_all = sorted_pages_by_group.get(gid)
                sorted_pages_by_group[gid] = (
                    l_pages
                    if prev_all is None or prev_all == l_pages
                    else tuple(sorted(set(prev_all) | set(l_pages)))
                )
            self._pending_warm_releases[req_id] = {
                "producer_engine_id": engine_id,
                "producer_request_id": meta.remote.request_id,
                "prefill_request_id": meta.remote.prefill_request_id,
                "request_generation": meta.request_generation,
                "handoff_epoch": meta.handoff_epoch,
                "consumer_engine_id": self.engine_id,
                "consumer_tp_rank": self.tp_rank,
                "expected_tp_size": self.world_size,
                **(
                    {}
                    if pipeline_stage(self)[1] == 1
                    else {
                        "consumer_pp_rank": pipeline_stage(self)[0],
                        "consumer_pp_size": pipeline_stage(self)[1],
                        "expected_world_size": unified_kv_world_size(self),
                    }
                ),
                "pages_by_group": sorted_pages_by_group,
                "decode_owned_pages_by_group": sorted_decode_owned_by_group,
            }
            # Until ACK, the producer may not yet have changed its row
            # ownership. Without conservation there is no writeback path, so
            # these pages remain pinned for the request lifetime; with
            # conservation the ACK enables safe eviction and writeback.
            from vllm.v1.unified_kv.warm_pins import register_warm_pins

            kv_groups = (
                self.kv_cache_config.kv_cache_groups
                if getattr(self, "kv_cache_config", None) is not None
                else None
            )
            local_decode_owned = (
                {
                    gid: pages
                    for gid, pages in sorted_decode_owned_by_group.items()
                    if gid >= len(kv_groups) or bool(kv_groups[gid].layer_names)
                }
                if kv_groups is not None
                else sorted_decode_owned_by_group
            )
            register_warm_pins(
                req_id,
                int(meta.request_generation),
                local_decode_owned,
                presorted=True,
            )

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()
        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)
        if meta.static_warm_transfers:
            self._read_static_warm_blocks(req_id, meta)
            return

        remote_logical_block_ids = (
            meta.initial_remote_block_ids
            if meta.initial_remote_block_ids is not None
            else meta.remote.block_ids
        )

        # Below this point blocks move as whole packed frames, which assumes
        # both sides lay a block out identically. The consumer's universal
        # block layout breaks that assumption, and only the per-layer path
        # above is geometry-independent. Fail closed rather than scatter a
        # frame across the wrong slots -- but only when bytes would actually
        # move: a request aborted before it was scheduled is registered with
        # an empty block list purely so this side notifies the producer to
        # release its prompt blocks, and that carries no payload.
        if (
            remote_logical_block_ids
            and self.local_packed_layer_regions
            and not self._packed_stride_matches.get(engine_id, True)
        ):
            raise RuntimeError(
                f"Unified KV: request {req_id!r} needs the whole-frame transfer "
                f"path, but the packed block layouts of this engine and "
                f"{engine_id!r} differ. Only requests carrying static warm "
                "transfers can cross an asymmetric packed layout."
            )

        remote_block_ids = self._logical_to_remote_kernel_block_ids(
            remote_logical_block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        local_block_ids = meta.local_physical_block_ids
        num_groups = len(local_block_ids)
        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=[
                    list(local_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
                remote_block_ids=[
                    list(remote_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
            )
            for rank in plan.all_source_ranks
        ]

        # D may have to perform multiple reads from different remote ranks.
        # MLA opt: when P TP > D TP, only a single read is executed for
        # the first remote rank (cache is duplicated)..
        if self.use_mla and tp_ratio < 0:
            assert len(read_specs) == 1

        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and not self.use_mla:
                assert remote_block_size == self.block_size
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[tp_ratio][i]
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            # Destination handle: remote_engine_id -> remote_rank -> handle.
            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            self._read_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                notify_completion=not self._unified_kv_demand_enabled,
            )

        if (
            self.use_mla
            and tp_ratio < 0
            and read_specs
            and not self._unified_kv_demand_enabled
        ):
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            notif_id = f"{meta.remote.request_id}:{self.world_size}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify != read_specs[0].remote_rank:
                    with self._nixl_lock:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        notify_completion: bool = True,
    ):
        """
        Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        if block_size_ratio > 1:
            # TODO (NickLucche) assume HMA is off. Change to handle multiple KV groups.
            assert not self._is_hma_required
            local_block_ids0 = local_block_ids[0] if local_block_ids else []
            remote_block_ids0 = remote_block_ids[0]
            local_block_ids_mapped = self.get_mapped_blocks(
                np.asarray(local_block_ids0), block_size_ratio
            ).tolist()
            if len(local_block_ids_mapped) > len(remote_block_ids0):
                # NOTE:
                # get_mapped_blocks will always expand block_ids for n times.
                # ex:
                # prefill block_ids with block_size as 4:
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                # Local decode block_ids with block_size as 16: [1, 2, 3]
                # expanded decode block_ids with get_mapped_blocks from [1, 2, 3] to
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
                # Then we clip local to align with prefill
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] to
                # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                local_block_ids_mapped = local_block_ids_mapped[
                    : len(remote_block_ids0)
                ]
            local_block_ids = [local_block_ids_mapped] if local_block_ids_mapped else []
            remote_block_ids = [remote_block_ids0]
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of D TP workers that will read from dst P. Propagate info
        # on notification so that dst worker can wait before freeing blocks.
        notif_id = f"{remote_request_id}:{self.world_size}".encode()

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if len(local_block_ids) == 0:
            self._recving_transfers.setdefault(request_id, [])
            # A full prefix cache hit is indicated with an empty list. Unified
            # partial residency retains the producer lease until decode ends.
            if not notify_completion:
                return
            agent_name = self._remote_agents[dst_engine_id][remote_rank]
            try:
                with self._nixl_lock:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()
            return

        assert (
            len(remote_block_ids)
            == len(local_block_ids)
            == len(self.kv_cache_config.kv_cache_groups)
        )
        remote_physical_per_logical = remote_info.remote_physical_blocks_per_logical
        local_block_ids, remote_block_ids = self._apply_prefix_caching(
            local_block_ids, remote_block_ids, remote_physical_per_logical
        )

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids.
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)
        if (
            self.num_regions == 1
            and not self._has_mamba
            and len(local_block_descs_ids) > 1
        ):
            seen_local: dict[int, int] = {}
            dedup_local: list[int] = []
            dedup_remote: list[int] = []
            for l_id, r_id in zip(
                local_block_descs_ids.tolist(), remote_block_descs_ids.tolist()
            ):
                prev_r = seen_local.get(l_id)
                if prev_r is None:
                    seen_local[l_id] = r_id
                    dedup_local.append(l_id)
                    dedup_remote.append(r_id)
                elif prev_r != r_id:
                    raise RuntimeError(
                        f"Conflicting packed-frame READ into local block {l_id}: "
                        f"remote {prev_r} vs {r_id} (req={request_id})"
                    )
            local_block_descs_ids = np.asarray(
                dedup_local, dtype=local_block_descs_ids.dtype
            )
            remote_block_descs_ids = np.asarray(
                dedup_remote, dtype=remote_block_descs_ids.dtype
            )
        if len(local_block_descs_ids) == 0:
            self._recving_transfers.setdefault(request_id, [])
            if notify_completion:
                agent_name = self._remote_agents[dst_engine_id][remote_rank]
                try:
                    with self._nixl_lock:
                        self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
                except Exception as e:
                    self._log_failure(
                        failure_type="notification_failed",
                        msg="P worker blocks will be freed after timeout.",
                        req_id=request_id,
                        error=e,
                        dst_engine_id=dst_engine_id,
                        remote_rank=remote_rank,
                        remote_agent_name=agent_name,
                    )
                    self.xfer_stats.record_failed_notification()
            return

        # Prepare transfer with Nixl.
        handle = None
        try:
            with self._nixl_lock:
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_xfer_side_handle,
                    local_block_descs_ids,
                    remote_xfer_side_handle,
                    remote_block_descs_ids,
                    notif_msg=notif_id if notify_completion else "",
                )

                # Begin async xfer.
                self.nixl_wrapper.transfer(handle)

            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
        except Exception as e:
            # mark all (logical) blocks for this request as invalid
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Marking blocks as invalid",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            self._handle_failed_transfer(request_id, handle)

    def _get_new_notifs(self) -> set[str]:
        """
        Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP scenario), wait
        for all consumers to be done pulling.

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        notified_req_ids = self._poll_new_notifs() | self._polled_notified_req_ids
        self._polled_notified_req_ids = frozenset()
        return notified_req_ids

    def _stash_new_notifs(self) -> None:
        """Handle the notifications received so far between step boundaries;
        ``get_finished`` reports the requests whose reads finished."""
        self._polled_notified_req_ids |= self._poll_new_notifs()

    def _stash_new_notifs_if_registered(self) -> None:
        if self.transfer_topo is not None:
            oob_lock = (
                self._oob_state_lock
                if self._oob_poll_thread is not None
                else nullcontext()
            )
            with oob_lock:
                self._stash_new_notifs()

    def _poll_new_notifs(self) -> set[str]:
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        negotiator = self._peer_fetch_negotiator
        with self._nixl_lock:
            raw_notifs = self.nixl_wrapper.get_new_notifs()
        for notifs in raw_notifs.values():
            for notif in notifs:
                # §9 messages carry msgpack, so they must be claimed before the
                # request-id decoding below.
                archive = getattr(self, "_archive", None)
                if archive is not None and archive.handle_notification(notif):
                    continue
                if notif.startswith(b"UKV_ARCHIVE_"):
                    # Optional messages from a mismatched peer must never reach
                    # the legacy UTF-8 request-id parser.
                    continue
                if negotiator is not None and negotiator.handle_notification(notif):
                    continue
                if notif.startswith(UKV_WARM_DONE):
                    payload = msgspec.msgpack.decode(notif[len(UKV_WARM_DONE) :])
                    self.record_unified_kv_warm_release(
                        request_id=str(payload["producer_request_id"]),
                        prefill_request_id=int(payload["prefill_request_id"]),
                        request_generation=int(payload["request_generation"]),
                        handoff_epoch=int(payload["handoff_epoch"]),
                        consumer_engine_id=str(payload["consumer_engine_id"]),
                        consumer_tp_rank=int(payload["consumer_tp_rank"]),
                        expected_tp_size=int(payload["expected_tp_size"]),
                        pages_by_group={
                            int(group_id): tuple(int(page) for page in pages)
                            for group_id, pages in payload["pages_by_group"].items()
                        },
                        decode_owned_pages_by_group={},
                        expected_world_size=int(payload.get("expected_world_size", 0)),
                    )
                    continue
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
                    continue

                req_id, tp_size = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # NOTE: `tp_ratio` is the opposite when swapping local<>remote
                n_consumers = int(tp_size)
                tp_ratio = self.transfer_topo.tp_ratio(n_consumers)

                # Number of reads *per producer* to wait for.
                # When remote D TP > local P TP we expect `tp_ratio` reads.
                consumers_per_producer = (
                    -tp_ratio if n_consumers > self.world_size else 1
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == consumers_per_producer
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids

    def _send_demand_terminal_notifications(self) -> None:
        # An archive holds its request until it retires; nothing to notify.
        # The deadline bounds this consumer's own hold, so it only starts once
        # the archive (bounded by its own timeout) lets go of the request.
        now = time.monotonic()
        candidates = []
        for req_id in self._demand_terminal_pending:
            if self._archive_holds_request(req_id):
                self._demand_terminal_deadlines[req_id] = (
                    now + self._demand_terminal_timeout_s
                )
            else:
                candidates.append(req_id)
        if not candidates:
            return
        from vllm.v1.unified_kv.replacement import pending_writeback_request_ids
        from vllm.v1.unified_kv.writeback_worker import reap_native_writebacks

        # Final results need replay even when archival and further steps are
        # off. The ledger bound to this process and every live coordinator are
        # both consulted: the deadline branch must not be weaker than the
        # steady-state hold below, or a timeout would retire a binding that a
        # non-ledger backend still owns.
        pending = reap_native_writebacks() | pending_writeback_request_ids()
        now = time.monotonic()
        for req_id in candidates:
            deadline = self._demand_terminal_deadlines.get(req_id)
            if deadline is not None and now >= deadline:
                if req_id in pending:
                    # Writeback still names this request's producer rows, so
                    # the binding, mirror and pins stay. This runs in
                    # get_finished, after the step's fault check has already
                    # consumed its input, so raising here would abort this
                    # rank alone and strand its siblings in the next
                    # collective. The per-layer drain owns that report
                    # (UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT) and routes it
                    # through the established fault channel. Report once per
                    # request: the hold is retried every step.
                    if req_id not in self._demand_terminal_drain_reported:
                        self._demand_terminal_drain_reported.add(req_id)
                        logger.error(
                            "Unified KV terminal writeback has not drained for "
                            "request %s; retaining its binding and owners "
                            "(%d request(s) pending across all backends)",
                            req_id,
                            len(pending),
                        )
                    continue
                logger.warning(
                    "Unified KV terminal notification for request %s timed out; "
                    "dropping consumer state and relying on producer lease TTL.",
                    req_id,
                )
                self._retire_request_binding(req_id)
                self._demand_terminal_pending.discard(req_id)
                self._demand_terminal_notified.pop(req_id, None)
                self._demand_terminal_deadlines.pop(req_id, None)
                self._demand_terminal_drain_reported.discard(req_id)
                self._demand_fetch_requests.pop(req_id, None)
                continue
            # Do not let producer pages go while the initial READ is active.
            if req_id in self._recving_transfers:
                continue
            meta = self._demand_fetch_requests.get(req_id)
            if meta is None or meta.remote is None:
                self._demand_terminal_pending.discard(req_id)
                continue
            # A request with a writeback still in flight must not let the
            # producer tear down its rows; the pending swap resolves against
            # them. Retried on the next step; the deadline above bounds the
            # hold.
            if req_id in pending:
                continue
            engine_id = meta.remote.engine_id
            plan = self.tp_mappings.get(engine_id)
            remote_agents = self._remote_agents.get(engine_id)
            if plan is None or remote_agents is None:
                continue
            notified = self._demand_terminal_notified.setdefault(req_id, set())
            notif_id = f"{meta.remote.request_id}:{self.world_size}".encode()
            for remote_rank in plan.all_source_ranks:
                if remote_rank in notified:
                    continue
                agent_name = remote_agents.get(remote_rank)
                if agent_name is None:
                    break
                try:
                    with self._nixl_lock:
                        self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
                except Exception as exc:
                    logger.warning(
                        "Unified KV terminal notification failed for request %s "
                        "remote rank %s: %s",
                        req_id,
                        remote_rank,
                        exc,
                    )
                    self.xfer_stats.record_failed_notification()
                    break
                notified.add(remote_rank)
            required = set(plan.all_source_ranks)
            if notified == required:
                self._retire_request_binding(req_id)
                self._demand_terminal_pending.discard(req_id)
                self._demand_terminal_notified.pop(req_id, None)
                self._demand_terminal_deadlines.pop(req_id, None)
                self._demand_terminal_drain_reported.discard(req_id)
                self._demand_fetch_requests.pop(req_id, None)

    def on_unified_kv_warm_ack(
        self,
        *,
        prefill_request_id: int,
        producer_request_id: str,
        request_generation: int | None = None,
        handoff_epoch: int | None = None,
    ) -> None:
        """Drop the warm-release state and pins once the producer has marked.

        The rows are decode-owned from this point, so further evictions must
        (and can) go through writeback; the pin's job is done.
        """
        for req_id, payload in list(self._pending_warm_releases.items()):
            if req_id in self._warm_ack_owner_conflicts:
                # A previous ACK for this request already lost the ownership
                # contest. The fault is latched; a retried ACK must not go on
                # to drop the payload and the pins it still protects.
                continue
            if int(payload["prefill_request_id"]) == int(prefill_request_id):
                if producer_request_id != payload["producer_request_id"]:
                    continue
                if (
                    request_generation is not None
                    and request_generation != payload["request_generation"]
                ):
                    continue
                if (
                    handoff_epoch is not None
                    and handoff_epoch != payload["handoff_epoch"]
                ):
                    continue
                from vllm.v1.unified_kv.writeback_worker import reap_native_writebacks

                # Older swaps must not replay over this new ownership update.
                reap_native_writebacks()
                mirror = getattr(self, "_archive_mirrors", {}).get(req_id)
                if mirror is not None:
                    # A mirror invalidated before this ACK (no usable producer
                    # directory, a replaced registration, a lost descriptor)
                    # only means archival is off for the request. This ACK
                    # changed no owner, so it must still release the payload
                    # and the pins it is the sole release path for.
                    was_valid = mirror.valid
                    for group_id, pages in payload["pages_by_group"].items():
                        group = self.kv_cache_config.kv_cache_groups[group_id]
                        for layer in group.layer_names:
                            mirror.mark_decode_owned(
                                layer,
                                tuple(pages),
                                request_generation=mirror.request_generation,
                                handoff_epoch=payload["handoff_epoch"],
                            )
                    if was_valid and not mirror.valid:
                        # Latched, not raised: this runs in get_finished, past
                        # this step's fault check. The payload and pins stay so
                        # the contested rows keep their protection.
                        from vllm.v1.unified_kv.peer_fetch import (
                            latch_connector_fault,
                        )

                        self._warm_ack_owner_conflicts.add(req_id)
                        latch_connector_fault(
                            "warm_ack_owner",
                            "Unified KV warm ACK changed archive owner for "
                            f"request {req_id}",
                        )
                        continue
                self._pending_warm_releases.pop(req_id, None)
                self._warm_release_sent.discard(req_id)
                if self._unified_kv_conserve_pool:
                    from vllm.v1.unified_kv.warm_pins import release_warm_pins

                    release_warm_pins(req_id)

    def _retire_request_binding(self, req_id: str) -> None:
        """Drop the owner binding and any unsent warm release for a request.

        The binding exists so that only this consumer can fetch or write back
        the request's rows; once the terminal notification has gone out (or
        timed out), no new fetch can legitimately name it.
        """
        from vllm.v1.unified_kv.replacement import pending_writeback_request_ids
        from vllm.v1.unified_kv.writeback_worker import reap_native_writebacks

        if req_id in reap_native_writebacks() | pending_writeback_request_ids():
            raise RuntimeError(
                "cannot retire a request with native writeback in flight"
            )
        negotiator = self._peer_fetch_negotiator
        meta = self._demand_fetch_requests.get(req_id)
        if negotiator is not None and meta is not None and meta.remote is not None:
            prefill_request_id = int(getattr(meta.remote, "prefill_request_id", 0))
            if prefill_request_id > 0:
                negotiator.retire_request_owner(prefill_request_id)
        self._pending_warm_releases.pop(req_id, None)
        self._warm_release_sent.discard(req_id)
        # The fault was already latched, so clearing the sticky marker costs no
        # guarantee; keeping it would make a later request that reuses this id
        # skip its warm release for the life of the process.
        self._warm_ack_owner_conflicts.discard(req_id)
        if getattr(self, "_archive", None) is not None:
            from vllm.v1.unified_kv.replacement import release_archive_source

            self._archive_mirrors.pop(req_id, None)
            release_archive_source(req_id)
        from vllm.v1.unified_kv.warm_pins import release_warm_pins

        release_warm_pins(req_id)

    def shutdown(self):
        if self._bg_warm_pull is not None:
            self._bg_warm_pull.shutdown()
            self._bg_warm_pull = None
        if self._bg_warm_inflight is not None:
            self._bg_warm_inflight.clear()
        unregister_host_slack_task(self._poll_oob_nixl_imports)
        if getattr(self, "_oob_poll_thread", None) is not None:
            self._oob_poll_stop = True
            if getattr(self, "_oob_wake_event", None) is not None:
                self._oob_wake_event.set()
            self._oob_poll_thread.join(timeout=2.0)
            self._oob_poll_thread = None
        if getattr(self, "_oob_cmd_subscriber", None) is not None:
            self._oob_cmd_subscriber.close()
            self._oob_cmd_subscriber = None
        # The copy engine outlives this process's streams, so it must be told to
        # exit before the memory it maps is deregistered below. Only its own
        # engine process can do that; for the session this worker fetches from,
        # the negotiator reports the unproven close and retains the regions.
        if getattr(self, "_peer_fetch_negotiator", None) is not None:
            self._peer_fetch_negotiator.shutdown()
            self._peer_fetch_negotiator = None
        super().shutdown()

    def _filter_finished_recving(
        self,
        done_recving: set[str],
        failed_recv_reqs: set[str],
        finished_req_ids: set[str],
    ) -> set[str]:
        if self._oob_import_inflight:
            from vllm.v1.unified_kv import ctrl_channel

            if ctrl_channel.ENABLED:
                for req_id in list(done_recving & self._oob_import_inflight):
                    done_recving.discard(req_id)
                    self._oob_import_inflight.discard(req_id)
                    ctrl_channel.init_sender(self.vllm_config)
                    ctrl_channel.send_load_done(
                        req_id,
                        rank=unified_kv_worker_rank(self),
                        world=unified_kv_world_size(self),
                        invalid_block_ids=(-1,) if req_id in failed_recv_reqs else (),
                    )
            else:
                self._oob_import_inflight -= done_recving
        if not (self._unified_kv_conserve_pool and self._unified_kv_demand_enabled):
            return done_recving
        bypass = failed_recv_reqs | finished_req_ids | self._demand_terminal_pending
        now = time.monotonic()
        for req_id in done_recving - bypass:
            if req_id in self._demand_fetch_requests:
                # Include the producer copy-engine startup budget (300s).
                self._pending_owner_recvs.setdefault(req_id, now + 300.0)
        ready = done_recving - self._pending_owner_recvs.keys()
        negotiator = self._peer_fetch_negotiator
        for req_id, deadline in list(self._pending_owner_recvs.items()):
            if req_id not in bypass:
                if negotiator is None:
                    raise RuntimeError("Unified KV conservation requires peer fetch")
                if not negotiator.ensure_request_ready(req_id):
                    if now >= deadline:
                        raise RuntimeError(
                            f"Unified KV owner binding timed out for request {req_id!r}"
                        )
                    continue
            ready.add(req_id)
            del self._pending_owner_recvs[req_id]
        return ready

    def get_finished(
        self, finished_req_ids: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        oob_lock = (
            self._oob_state_lock if self._oob_poll_thread is not None else nullcontext()
        )
        with oob_lock:
            return self._get_finished_locked(finished_req_ids)

    def _get_finished_locked(
        self, finished_req_ids: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        if finished_req_ids:
            if self._pending_warm_posts:
                for req_id in finished_req_ids & self._pending_warm_posts.keys():
                    self._pending_warm_posts.pop(req_id, None)
            if self._pending_c4a_swap_reads:
                for rid in finished_req_ids:
                    self._pending_c4a_swap_reads.pop(rid, None)
            if self._bg_warm_pull is not None and self._bg_warm_inflight:
                for req_id in finished_req_ids & self._bg_warm_inflight:
                    self._bg_warm_inflight.discard(req_id)
                    self._bg_warm_pull.cancel(req_id)
                    self._recving_transfers.pop(req_id, None)
                    self._recving_metadata.pop(req_id, None)
        done_sending, done_recving = super().get_finished(finished_req_ids)
        if self._bg_warm_inflight and done_recving:
            for req_id in list(done_recving & self._bg_warm_inflight):
                self._bg_warm_inflight.discard(req_id)
                if self._bg_warm_pull is not None:
                    self._bg_warm_pull.cancel(req_id)
                self._recving_transfers.pop(req_id, None)
        archive = getattr(self, "_archive", None)
        if archive is not None:
            self._poll_archives()
            done_sending.update(archive.take_finished())
            done_sending.update(self._archive_local_finished)
            self._archive_local_finished.clear()
        self._send_pending_warm_releases()
        if finished_req_ids:
            newly_finished = finished_req_ids & self._demand_fetch_requests.keys()
            self._demand_terminal_pending.update(newly_finished)
            deadline = time.monotonic() + self._demand_terminal_timeout_s
            for req_id in newly_finished:
                self._demand_terminal_deadlines.setdefault(req_id, deadline)
                # A finished request takes no more decode steps, so its warm
                # pages can never be evicted and the queued warm release is
                # moot. Dropping it here avoids a straggler WARM_DONE racing
                # the producer's retirement of the same request.
                if not self._archive_holds_request(req_id):
                    self._pending_warm_releases.pop(req_id, None)
        self._send_demand_terminal_notifications()
        return done_sending, done_recving

    def _send_pending_warm_releases(self) -> None:
        negotiator = self._peer_fetch_negotiator
        for req_id, payload in list(self._pending_warm_releases.items()):
            if req_id in self._warm_release_sent:
                continue
            if req_id in self._recving_transfers:
                continue
            if _WARM_TIMING:
                stamps = self._warm_timing.setdefault(req_id, [0.0, 0.0])
                if not stamps[1]:
                    stamps[1] = time.time()
            if req_id in self._demand_terminal_pending:
                # The request already finished: its terminal notification is
                # queued, the producer will retire the request on it, and a
                # warm completion sent now would race that retirement as a
                # straggler. The warm pins are released by the terminal path.
                continue
            if negotiator is None:
                engine_id = str(payload["producer_engine_id"])
                agent_name = (self._remote_agents.get(engine_id) or {}).get(
                    self.tp_rank
                )
                if agent_name is None:
                    continue
                direct_payload = dict(payload)
                direct_payload["decode_owned_pages_by_group"] = {}
                msg = UKV_WARM_DONE + msgspec.msgpack.encode(direct_payload)
                with self._nixl_lock:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=msg)
                self._pending_warm_releases.pop(req_id, None)
                continue
            prefill_request_id = int(payload["prefill_request_id"])
            if self._unified_kv_conserve_pool and not negotiator.ensure_owner_binding(
                prefill_request_id
            ):
                continue
            negotiator.send_warm_done(payload)
            self._warm_release_sent.add(req_id)
            if _WARM_TIMING:
                posted, read_done = self._warm_timing.pop(req_id, (0.0, 0.0))
                logger.info(
                    "ukvwarmd %s",
                    json.dumps(
                        {
                            "id": payload["producer_request_id"],
                            "rank": self.tp_rank,
                            "posted": posted,
                            "read_done": read_done,
                            "sent": time.time(),
                        }
                    ),
                )
