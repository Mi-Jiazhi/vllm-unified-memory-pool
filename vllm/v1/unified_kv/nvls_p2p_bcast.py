# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ultra-low-latency NVLS/P2P int32 broadcast for Decode TP topk alignment.

Under Route 2 NVLS multicast, all K Decode TP ranks must publish bitwise-
identical FetchRequests. This module replaces NCCL broadcast (~11 us/layer)
with a 4-GPU Hopper NVLS ``multimem.st`` broadcast (~2-3 us) chained with
SM90 Programmatic Dependent Launch (PDL) and optional TP0 side-stream fork so
TP0's ``cooperative_topk_pdl -> DPM`` PDL overlap is 100% preserved while
TP1..K-1's ``DPM`` Phase 0 runs ahead of time while waiting on TP0.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


@dataclass
class _P2pBcastChannel:
    ext: Any
    rank: int
    world_size: int
    device: int
    local_ptr: int
    peer_ptrs: list[int]
    max_elems: int
    # 4-GPU NVLS multicast payload (0 if fallback to unicast P2P slots).
    mc_payload_ptr: int = 0
    local_payload_ptr: int = 0
    vmm_tensor: torch.Tensor | None = None
    mc_obj_id: int = 0
    # TP0 side-stream fork handles (preserve cooperative_topk_pdl -> DPM PDL).
    bcast_stream: torch.cuda.Stream | None = None
    fork_ev: torch.cuda.Event | None = None
    done_ev: torch.cuda.Event | None = None
    pending_join: bool = False
    pending_join_capturing: bool = False


_CHANNELS: dict[int, _P2pBcastChannel | None] = {}
_CHANNEL_BY_DEVICE: dict[int, _P2pBcastChannel] = {}


def _setup_nvls_payload(
    ext: Any,
    tp_group: Any,
    rank: int,
    world_size: int,
    device: int,
) -> tuple[torch.Tensor | None, int, int, int]:
    """Build a 4-GPU NVLS multicast payload buffer across Decode TP ranks.

    Returns ``(vmm_tensor, mc_obj_id, mc_payload_ptr_on_rank0, local_payload_ptr)``.
    """
    if (
        os.environ.get("UNIFIED_KV_NVLS_TOPK_MULTIMEM", "1") == "0"
        or not hasattr(ext, "nvls_map_multicast")
        or not hasattr(ext, "p2p_bcast_nvls_payload_bytes")
        or not bool(ext.nvls_supported(device))
    ):
        return None, 0, 0, 0

    from vllm.v1.unified_kv.nvls_fd_broker import _recv_msg, _send_msg

    payload_bytes = int(ext.p2p_bcast_nvls_payload_bytes())
    vmm_tensor, alloc_bytes = ext.alloc_vmm_staging(payload_bytes, device, world_size)
    local_payload_ptr = int(vmm_tensor.data_ptr())

    mc_obj_id = 0
    mc_payload_ptr = 0
    sock_path: Path | None = None
    srv_sock: socket.socket | None = None
    srv_err: list[BaseException] = []

    try:
        if rank == 0:
            mc_obj_id, mc_fd = ext.nvls_create_multicast(alloc_bytes, world_size)
            ext.nvls_add_device(mc_obj_id, device)
            sock_path = Path(
                f"/tmp/ukv_nvls_bcast_{os.getpid()}_{id(tp_group) & 0xFFFF}.sock"
            )
            if sock_path.exists():
                sock_path.unlink()
            srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv_sock.bind(str(sock_path))
            srv_sock.listen(world_size)
            srv_sock.settimeout(30.0)

            def _serve_fds() -> None:
                assert srv_sock is not None
                try:
                    for _ in range(world_size - 1):
                        conn, _ = srv_sock.accept()
                        try:
                            conn.settimeout(30.0)
                            _send_msg(
                                conn,
                                {"op": "mc_fd", "alloc_bytes": int(alloc_bytes)},
                                fd=int(mc_fd),
                            )
                            ack, _ = _recv_msg(conn, expect_fd=False)
                            if ack.get("op") != "ok":
                                raise RuntimeError(f"bad bcast ack: {ack!r}")
                        finally:
                            conn.close()
                except BaseException as exc:  # noqa: BLE001
                    srv_err.append(exc)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(int(mc_fd))

            srv_thread = threading.Thread(
                target=_serve_fds, name="ukv-nvls-bcast-fd", daemon=True
            )
            srv_thread.start()
            meta = [str(sock_path), int(alloc_bytes)]
            dist.broadcast_object_list(
                meta, src=tp_group.ranks[0], group=tp_group.cpu_group
            )
            srv_thread.join(timeout=30.0)
            if srv_err:
                raise srv_err[0]
            if srv_thread.is_alive():
                raise TimeoutError("NVLS bcast FD server timed out")
        else:
            meta: list[Any] = [None, None]
            dist.broadcast_object_list(
                meta, src=tp_group.ranks[0], group=tp_group.cpu_group
            )
            r_sock_path = str(meta[0])
            r_alloc_bytes = int(meta[1])
            if r_alloc_bytes != int(alloc_bytes):
                raise RuntimeError(
                    f"NVLS bcast alloc_bytes mismatch: {alloc_bytes} vs {r_alloc_bytes}"
                )
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.settimeout(30.0)
            t0 = time.monotonic()
            try:
                while True:
                    try:
                        conn.connect(r_sock_path)
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if time.monotonic() - t0 > 30.0:
                            raise
                        time.sleep(0.02)
                msg, mc_fd = _recv_msg(conn, expect_fd=True)
                if msg.get("op") != "mc_fd" or mc_fd is None:
                    raise RuntimeError(f"unexpected bcast mc_fd msg: {msg!r}")
                mc_obj_id = int(
                    ext.nvls_import_multicast(int(mc_fd), r_alloc_bytes, device, True)
                )
                with contextlib.suppress(OSError):
                    os.close(int(mc_fd))
                _send_msg(conn, {"op": "ok"})
            finally:
                conn.close()

        # Barrier: ALL world_size Decode GPUs have called AddDevice.
        dist.barrier(group=tp_group.cpu_group)
        # All members (including TP0!) bind local VMM physical memory and map
        # the multicast VA so every rank can issue NVLS multimem.st for
        # symmetric AllGather (not only rank 0 for broadcast).
        ext.nvls_bind_staging(mc_obj_id, local_payload_ptr)
        dist.barrier(group=tp_group.cpu_group)
        mc_payload_ptr = int(ext.nvls_map_multicast(mc_obj_id, device))
        dist.barrier(group=tp_group.cpu_group)
        return vmm_tensor, mc_obj_id, mc_payload_ptr, local_payload_ptr
    except Exception:
        logger.exception(
            "NVLS multicast payload setup for topk broadcast failed; "
            "falling back to unicast P2P slots"
        )
        if mc_obj_id and hasattr(ext, "nvls_release_multicast"):
            with contextlib.suppress(Exception):
                ext.nvls_release_multicast(mc_obj_id)
        return None, 0, 0, 0
    finally:
        if srv_sock is not None:
            with contextlib.suppress(OSError):
                srv_sock.close()
        if sock_path is not None and sock_path.exists():
            with contextlib.suppress(OSError):
                sock_path.unlink()


def ensure_nvls_p2p_bcast(tp_group: Any) -> _P2pBcastChannel | None:
    """Initialize (once per TP group) the NVLS/P2P broadcast channel.

    Must be called outside CUDA Graph capture (e.g. during staging registration)
    because it allocates device memory and exchanges handles via the TP CPU
    process group.
    """
    key = id(tp_group)
    if key in _CHANNELS:
        return _CHANNELS[key]

    world_size = int(getattr(tp_group, "world_size", 1))
    rank = int(getattr(tp_group, "rank_in_group", 0))
    if world_size <= 1:
        _CHANNELS[key] = None
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as worker,
        )
        from vllm.v1.unified_kv.peer_fetch import local_host_identity

        ext = worker.load_extension()
        if not hasattr(ext, "p2p_bcast_i32"):
            logger.warning(
                "unified_kv_peer_fetch lacks p2p_bcast_i32; "
                "falling back to NCCL broadcast"
            )
            _CHANNELS[key] = None
            return None

        device = int(torch.accelerator.current_device_index())
        region_bytes = int(ext.p2p_bcast_region_bytes())
        max_elems = int(ext.p2p_bcast_max_elems())
        local_ptr = int(ext.alloc_device(region_bytes, device))
        handle, offset, _ = ext.export_region(local_ptr)
        my_info = {
            "host": local_host_identity(),
            "device": device,
            "handle": bytes(handle),
            "offset": int(offset),
        }
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, my_info, group=tp_group.cpu_group)

        hosts = {g["host"] for g in gathered if g is not None}
        if len(hosts) != 1 or any(g is None for g in gathered):
            logger.warning(
                "NVLS P2P topk broadcast requires same-host TP ranks; "
                "falling back to NCCL"
            )
            ext.free_device(local_ptr)
            _CHANNELS[key] = None
            return None

        peer_ptrs: list[int] = [0] * world_size
        peer_ptrs[rank] = local_ptr
        # Full mesh: every rank opens every peer's control/fallback region to
        # support both rank-0 broadcast and symmetric all-to-all AllGather.
        for r in range(world_size):
            if r == rank:
                continue
            info = gathered[r]
            assert info is not None
            peer_ptrs[r] = int(
                ext.open_region(info["handle"], int(info["offset"]), device)
            )

        vmm_tensor, mc_obj_id, mc_payload_ptr, local_payload_ptr = _setup_nvls_payload(
            ext, tp_group, rank, world_size, device
        )

        bcast_stream = (
            torch.cuda.Stream(device=device, priority=-1) if rank == 0 else None
        )
        fork_ev = torch.cuda.Event() if rank == 0 else None
        done_ev = torch.cuda.Event() if rank == 0 else None

        chan = _P2pBcastChannel(
            ext=ext,
            rank=rank,
            world_size=world_size,
            device=device,
            local_ptr=local_ptr,
            peer_ptrs=peer_ptrs,
            max_elems=max_elems,
            mc_payload_ptr=mc_payload_ptr,
            local_payload_ptr=local_payload_ptr,
            vmm_tensor=vmm_tensor,
            mc_obj_id=mc_obj_id,
            bcast_stream=bcast_stream,
            fork_ev=fork_ev,
            done_ev=done_ev,
        )
        _CHANNELS[key] = chan
        _CHANNEL_BY_DEVICE[device] = chan
        logger.info(
            "Unified KV NVLS P2P topk channel ready: rank=%d/%d device=%d "
            "nvls_multimem=%s allgather=%s region=%dB max_elems=%d",
            rank,
            world_size,
            device,
            bool(mc_payload_ptr and local_payload_ptr),
            hasattr(ext, "p2p_allgather_i32"),
            region_bytes,
            max_elems,
        )
        return chan
    except Exception:
        logger.exception(
            "Failed to initialize NVLS P2P topk broadcast; falling back to NCCL"
        )
        _CHANNELS[key] = None
        return None


def join_nvls_p2p_bcast(device: int) -> None:
    """Join TP0's forked side-stream topk broadcast back into current stream."""
    chan = _CHANNEL_BY_DEVICE.get(device)
    if chan is None or not chan.pending_join:
        return
    capturing = torch.cuda.is_current_stream_capturing()
    if chan.pending_join_capturing != capturing:
        # Stale flag from an aborted capture; never cross capture boundaries.
        chan.pending_join = False
        return
    assert chan.done_ev is not None
    torch.cuda.current_stream(device).wait_event(chan.done_ev)
    chan.pending_join = False


def p2p_broadcast_topk(tensor: torch.Tensor, tp_group: Any) -> bool:
    """Broadcast contiguous int32 ``tensor`` from TP0 to TP1..K-1.

    Uses 4-GPU NVLS ``multimem.st`` when initialized (else 3x P2P fallback).
    On TP0 inside full-step CUDA Graph capture (with ``UNIFIED_KV_NVLS_BCAST_FORK=1``,
    default), forks the send onto a high-priority side stream so TP0 keeps the
    full 10 us ``cooperative_topk_pdl -> DPM`` SM90 PDL overlap; caller joins
    via :func:`join_nvls_p2p_bcast` after DPM (or before next indexer overwrite).
    """
    chan = _CHANNELS.get(id(tp_group))
    if chan is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        chan = ensure_nvls_p2p_bcast(tp_group)
        if chan is None:
            return False
    if (
        not tensor.is_cuda
        or not tensor.is_contiguous()
        or tensor.dtype != torch.int32
        or tensor.numel() > chan.max_elems
    ):
        return False

    from vllm.v1.unified_kv.full_step_graph import is_full_step_capturing

    fork_ok = (
        chan.rank == 0
        and chan.bcast_stream is not None
        and chan.fork_ev is not None
        and chan.done_ev is not None
        and os.environ.get("UNIFIED_KV_NVLS_BCAST_FORK", "1") != "0"
        and is_full_step_capturing()
    )
    if fork_ok:
        main_stream = torch.cuda.current_stream(chan.device)
        assert chan.fork_ev is not None and chan.done_ev is not None
        assert chan.bcast_stream is not None
        chan.fork_ev.record(main_stream)
        chan.bcast_stream.wait_event(chan.fork_ev)
        with torch.cuda.stream(chan.bcast_stream):
            chan.ext.p2p_bcast_i32(
                tensor,
                chan.rank,
                chan.world_size,
                chan.local_ptr,
                chan.peer_ptrs,
                chan.mc_payload_ptr,
                chan.local_payload_ptr,
                False,
            )
            chan.done_ev.record(chan.bcast_stream)
        chan.pending_join = True
        chan.pending_join_capturing = True
        return True

    chan.ext.p2p_bcast_i32(
        tensor,
        chan.rank,
        chan.world_size,
        chan.local_ptr,
        chan.peer_ptrs,
        chan.mc_payload_ptr,
        chan.local_payload_ptr,
        True,
    )
    return True


def compute_decode_tp_shard(
    batch_size: int,
    rank: int,
    world_size: int,
    min_reqs: int,
    enabled: bool = True,
) -> tuple[int, int, bool]:
    """Compute static request shard ``[req_start, req_end)`` for TP batch-split.

    The first ``batch_size % world_size`` ranks receive ``base + 1`` requests;
    the remaining ranks receive ``base`` requests (possibly 0 when
    ``min_reqs <= batch_size < world_size``). Returns ``(0, batch_size, False)``
    whenever batch-split is inactive.
    """
    if (
        not enabled
        or world_size <= 1
        or batch_size < min_reqs
        or os.getenv("DSV4_PER_HEAD_TOPK_TRACE_PATH")
    ):
        return 0, batch_size, False
    base, rem = divmod(batch_size, world_size)
    if rank < rem:
        start = rank * (base + 1)
        end = start + base + 1
    else:
        start = rem * (base + 1) + (rank - rem) * base
        end = start + base
    return start, end, True


def has_p2p_allgather_channel(tp_group: Any) -> bool:
    """Return True iff the P2P/NVLS channel with ``p2p_allgather_i32`` is ready."""
    chan = _CHANNELS.get(id(tp_group))
    return chan is not None and hasattr(chan.ext, "p2p_allgather_i32")


def p2p_allgather_topk(
    tensor: torch.Tensor,
    local_elem_offset: int,
    local_elem_count: int,
    tp_group: Any,
    *,
    use_pdl: bool = False,
) -> bool:
    """Symmetrically AllGather contiguous int32 ``tensor`` across Decode TP ranks.

    Each rank publishes ``tensor.view(-1)[local_elem_offset : +local_elem_count]``
    and receives all peers' shards in-place so all TP ranks observe bitwise-
    identical ``tensor``. Returns ``False`` if the P2P/NVLS channel is
    unavailable (caller should fall back to NCCL).
    """
    chan = _CHANNELS.get(id(tp_group))
    if chan is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        chan = ensure_nvls_p2p_bcast(tp_group)
        if chan is None:
            return False
    if (
        not hasattr(chan.ext, "p2p_allgather_i32")
        or not tensor.is_cuda
        or not tensor.is_contiguous()
        or tensor.dtype != torch.int32
        or tensor.numel() > chan.max_elems
    ):
        return False

    chan.ext.p2p_allgather_i32(
        tensor,
        int(local_elem_offset),
        int(local_elem_count),
        chan.rank,
        chan.world_size,
        chan.local_ptr,
        chan.peer_ptrs,
        chan.mc_payload_ptr,
        chan.local_payload_ptr,
        bool(use_pdl),
    )
    return True


def allgather_topk_with_fallback(
    bcast_buf: torch.Tensor,
    *,
    batch_size: int,
    next_n: int,
    req_start: int,
    req_end: int,
    tp_group: Any,
    use_p2p: bool = True,
    use_pdl: bool = False,
) -> None:
    """AllGather sharded decode ``topk_indices`` into ``bcast_buf`` in-place.

    Uses the ultra-low-latency NVLS/P2P kernel when available and falls back to
    a CUDA-Graph-safe padded ``tp_group.all_gather`` otherwise.
    """
    row_width = int(bcast_buf.shape[1])
    tok_start = req_start * next_n
    tok_end = req_end * next_n
    local_rows = tok_end - tok_start

    if use_p2p and p2p_allgather_topk(
        bcast_buf,
        tok_start * row_width,
        local_rows * row_width,
        tp_group,
        use_pdl=use_pdl,
    ):
        return

    world_size = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    if batch_size % world_size == 0:
        gathered = tp_group.all_gather(
            bcast_buf[tok_start:tok_end].contiguous(), dim=0
        )
        bcast_buf.copy_(gathered)
        return

    max_local_reqs = (batch_size + world_size - 1) // world_size
    max_local_rows = max_local_reqs * next_n
    send_buf = bcast_buf.new_empty((max_local_rows, row_width))
    if local_rows > 0:
        send_buf[:local_rows].copy_(bcast_buf[tok_start:tok_end])
    gathered = tp_group.all_gather(send_buf, dim=0)
    for r in range(world_size):
        if r == rank:
            continue
        r_start, r_end, _ = compute_decode_tp_shard(
            batch_size, r, world_size, min_reqs=1, enabled=True
        )
        r_rows = (r_end - r_start) * next_n
        if r_rows > 0:
            src_off = r * max_local_rows
            dst_off = r_start * next_n
            bcast_buf[dst_off : dst_off + r_rows].copy_(
                gathered[src_off : src_off + r_rows]
            )
