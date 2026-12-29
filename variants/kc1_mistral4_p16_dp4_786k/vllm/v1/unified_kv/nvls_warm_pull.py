# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP-sharded Static Warm-Pull channel over Hopper NVLS multimem.st or 4-peer IPC.

Eliminates the 4x Producer GPU unicast read amplification and Decode L2 cache
thrashing during static KV handoff on replicated-KV MLA Decode TP groups:
  - Path 2B (preferred): Decode packed KV backing is allocated via CUDA VMM and
    bound into a 4-GPU Hopper NVLS multicast object. Each Decode TP rank reads
    only its 1/tp_size shard from the co-located Producer GPU and emits a single
    ``multimem.st.relaxed.sys.global.v4.f32`` hardware multicast store.
  - Path 2A (fallback): If VMM/NVLS is disabled or unavailable, each Decode TP
    rank opens CUDA IPC handles to peers' packed KV backing, reads its 1/tp_size
    shard, and fans out with ``st.global.cs.v4.u32`` L2-bypass writes.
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

# Map backing storage data_ptr -> rounded VMM allocation size in bytes.
_VMM_PACKED_KV_ALLOC_BYTES: dict[int, int] = {}

IPC_WARM_DONE_RING_SLOTS = 1024


def sharded_warm_pull_enabled() -> bool:
    return (
        os.environ.get("UNIFIED_KV_IPC_WARM_PULL", "0") == "1"
        and os.environ.get("UNIFIED_KV_IPC_WARM_SHARDED", "0") == "1"
    )


def nvls_warm_pull_enabled() -> bool:
    return (
        sharded_warm_pull_enabled()
        and os.environ.get("UNIFIED_KV_IPC_WARM_NVLS", "1") != "0"
    )


def allocate_vmm_packed_kv_backing(
    num_bytes: int,
    device: torch.device,
    tp_size: int,
) -> torch.Tensor | None:
    """Allocate Decode's packed KV cache backing using CUDA VMM for NVLS."""
    if not nvls_warm_pull_enabled() or device.type != "cuda" or tp_size <= 1:
        return None
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as _mps_worker,
        )

        ext = _mps_worker.load_extension()
        device_idx = int(
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        if not hasattr(ext, "alloc_vmm_staging") or not bool(
            ext.nvls_supported(device_idx)
        ):
            logger.warning(
                "UNIFIED_KV_IPC_WARM_NVLS requested but NVLS unsupported on "
                "cuda:%d; falling back to standard packed KV allocation",
                device_idx,
            )
            return None
        flat_u8, alloc_bytes = ext.alloc_vmm_staging(
            int(num_bytes), device_idx, int(tp_size)
        )
        ptr = int(flat_u8.data_ptr())
        _VMM_PACKED_KV_ALLOC_BYTES[ptr] = int(alloc_bytes)
        overhead_mb = (int(alloc_bytes) - int(num_bytes)) / (1024.0 * 1024.0)
        logger.info(
            "Unified KV Decode packed KV allocated via CUDA VMM for NVLS "
            "warm-pull: logical=%dB alloc=%dB overhead=%.2f MiB device=cuda:%d "
            "tp_size=%d ptr=0x%x",
            int(num_bytes),
            int(alloc_bytes),
            overhead_mb,
            device_idx,
            int(tp_size),
            ptr,
        )
        return flat_u8.view(torch.int8)
    except Exception:
        logger.exception(
            "Failed to allocate VMM packed KV cache for NVLS warm-pull; "
            "falling back to standard allocation"
        )
        return None


@dataclass
class IpcWarmShardedChannel:
    mode: str  # "nvls" or "p2p"
    ext: Any
    rank: int
    world_size: int
    device: int
    tp_cpu_group: Any
    local_kv_ptr: int
    mc_kv_ptr: int
    mc_obj_id: int
    peer_kv_ptrs: list[int]
    local_done_ptr: int
    peer_done_ptrs: list[int]
    h_done_pinned: torch.Tensor
    poll_stream: torch.cuda.Stream
    ring_slots: int = IPC_WARM_DONE_RING_SLOTS


def _setup_nvls_kv_multicast(
    ext: Any,
    tp_group: Any,
    rank: int,
    world_size: int,
    device: int,
    local_kv_ptr: int,
    alloc_bytes: int,
) -> tuple[int, int]:
    """Bind all TP ranks' VMM packed KV backings into one NVLS multicast VA."""
    from vllm.v1.unified_kv.nvls_fd_broker import _recv_msg, _send_msg

    mc_obj_id = 0
    sock_path: Path | None = None
    srv_sock: socket.socket | None = None
    srv_err: list[BaseException] = []

    try:
        if rank == 0:
            mc_obj_id, mc_fd = ext.nvls_create_multicast(alloc_bytes, world_size)
            ext.nvls_add_device(mc_obj_id, device)
            sock_path = Path(
                f"/tmp/ukv_nvls_warmkv_{os.getpid()}_{id(tp_group) & 0xFFFF}.sock"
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
                                raise RuntimeError(f"bad warmkv ack: {ack!r}")
                        finally:
                            conn.close()
                except BaseException as exc:  # noqa: BLE001
                    srv_err.append(exc)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(int(mc_fd))

            srv_thread = threading.Thread(
                target=_serve_fds, name="ukv-nvls-warmkv-fd", daemon=True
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
                raise TimeoutError("NVLS warmkv FD server timed out")
        else:
            meta = [None, None]
            dist.broadcast_object_list(
                meta, src=tp_group.ranks[0], group=tp_group.cpu_group
            )
            r_sock_path = str(meta[0])
            r_alloc_bytes = int(meta[1])
            if r_alloc_bytes != int(alloc_bytes):
                raise RuntimeError(
                    f"NVLS warmkv alloc_bytes mismatch: {alloc_bytes} vs {r_alloc_bytes}"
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
                    raise RuntimeError(f"unexpected warmkv mc_fd msg: {msg!r}")
                mc_obj_id = int(
                    ext.nvls_import_multicast(int(mc_fd), r_alloc_bytes, device, True)
                )
                with contextlib.suppress(OSError):
                    os.close(int(mc_fd))
                _send_msg(conn, {"op": "ok"})
            finally:
                conn.close()

        # Barrier: all TP GPUs have called AddDevice.
        dist.barrier(group=tp_group.cpu_group)
        ext.nvls_bind_staging(mc_obj_id, local_kv_ptr)
        dist.barrier(group=tp_group.cpu_group)
        mc_kv_ptr = int(ext.nvls_map_multicast(mc_obj_id, device))
        dist.barrier(group=tp_group.cpu_group)
        return mc_obj_id, mc_kv_ptr
    except Exception:
        if mc_obj_id and hasattr(ext, "nvls_release_multicast"):
            with contextlib.suppress(Exception):
                ext.nvls_release_multicast(mc_obj_id)
        raise
    finally:
        if srv_sock is not None:
            with contextlib.suppress(OSError):
                srv_sock.close()
        if sock_path is not None and sock_path.exists():
            with contextlib.suppress(OSError):
                sock_path.unlink()


def init_ipc_warm_sharded_channel(
    storage: torch.UntypedStorage,
    layout_fingerprint: tuple[Any, ...],
    tp_group: Any,
) -> IpcWarmShardedChannel | None:
    """Initialize TP-sharded NVLS or P2P static warm-pull channel on Decode."""
    if not sharded_warm_pull_enabled():
        return None
    world_size = int(getattr(tp_group, "world_size", 1))
    rank = int(getattr(tp_group, "rank_in_group", 0))
    if world_size <= 1 or world_size > 8:
        return None

    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as _mps_worker,
        )
        from vllm.v1.unified_kv.peer_fetch import local_host_identity

        ext = _mps_worker.load_extension()
        if not (
            hasattr(ext, "ipc_warm_pull_sharded_nvls")
            and hasattr(ext, "ipc_warm_pull_sharded_p2p")
            and hasattr(ext, "ipc_warm_signal_done")
            and hasattr(ext, "ipc_warm_read_done_ring")
        ):
            logger.warning(
                "unified_kv_peer_fetch lacks sharded warm-pull symbols; "
                "staying on unicast L2-bypass"
            )
            return None

        device = int(storage.device.index)
        local_kv_ptr = int(storage.data_ptr())
        storage_bytes = int(storage.nbytes())
        vmm_alloc_bytes = int(_VMM_PACKED_KV_ALLOC_BYTES.get(local_kv_ptr, 0))

        # Allocate 4 KB (1024 x uint32) device done-counter ring & zero it.
        ring_bytes = IPC_WARM_DONE_RING_SLOTS * 4
        local_done_ptr = int(ext.alloc_device(ring_bytes, device))
        ext.view_bytes(local_done_ptr, ring_bytes, device).zero_()
        torch.cuda.synchronize(device)
        done_handle, done_offset, _ = ext.export_region(local_done_ptr)

        kv_handle: bytes | None = None
        kv_offset = 0
        if vmm_alloc_bytes == 0:
            h_kv, off_kv, _ = ext.export_region(local_kv_ptr)
            kv_handle = bytes(h_kv)
            kv_offset = int(off_kv)

        my_info = {
            "host": local_host_identity(),
            "device": device,
            "storage_bytes": storage_bytes,
            "vmm_alloc_bytes": vmm_alloc_bytes,
            "layout_fingerprint": layout_fingerprint,
            "done_handle": bytes(done_handle),
            "done_offset": int(done_offset),
            "kv_handle": kv_handle,
            "kv_offset": kv_offset,
        }
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, my_info, group=tp_group.cpu_group)

        if any(g is None for g in gathered):
            ext.free_device(local_done_ptr)
            return None

        hosts = {g["host"] for g in gathered if g is not None}
        if len(hosts) != 1:
            logger.warning(
                "Sharded warm-pull requires same-host TP ranks; got hosts=%s",
                hosts,
            )
            ext.free_device(local_done_ptr)
            return None

        sizes = {g["storage_bytes"] for g in gathered if g is not None}
        fps = {g["layout_fingerprint"] for g in gathered if g is not None}
        if len(sizes) != 1 or len(fps) != 1:
            logger.warning(
                "Sharded warm-pull requires identical packed KV layout across "
                "TP ranks (sizes=%s); staying on unicast",
                sizes,
            )
            ext.free_device(local_done_ptr)
            return None

        peer_done_ptrs: list[int] = [0] * world_size
        peer_done_ptrs[rank] = local_done_ptr
        for r in range(world_size):
            if r == rank:
                continue
            info = gathered[r]
            assert info is not None
            peer_done_ptrs[r] = int(
                ext.open_region(info["done_handle"], int(info["done_offset"]), device)
            )

        vmm_sizes = {int(g["vmm_alloc_bytes"]) for g in gathered if g is not None}
        mc_obj_id = 0
        mc_kv_ptr = 0
        peer_kv_ptrs: list[int] = [0] * world_size
        mode = ""

        if (
            nvls_warm_pull_enabled()
            and len(vmm_sizes) == 1
            and next(iter(vmm_sizes)) > 0
            and bool(ext.nvls_supported(device))
        ):
            alloc_bytes = next(iter(vmm_sizes))
            mc_obj_id, mc_kv_ptr = _setup_nvls_kv_multicast(
                ext, tp_group, rank, world_size, device, local_kv_ptr, alloc_bytes
            )
            mode = "nvls"
        else:
            if any(g["kv_handle"] is None for g in gathered if g is not None):
                logger.warning(
                    "Sharded warm-pull P2P fallback unavailable (missing kv_handle)"
                )
                ext.free_device(local_done_ptr)
                return None
            peer_kv_ptrs[rank] = local_kv_ptr
            for r in range(world_size):
                if r == rank:
                    continue
                info = gathered[r]
                assert info is not None
                peer_kv_ptrs[r] = int(
                    ext.open_region(info["kv_handle"], int(info["kv_offset"]), device)
                )
            mode = "p2p"

        h_done_pinned = torch.zeros(
            IPC_WARM_DONE_RING_SLOTS, dtype=torch.int32, pin_memory=True
        )
        poll_stream = torch.cuda.Stream(device=device, priority=0)
        chan = IpcWarmShardedChannel(
            mode=mode,
            ext=ext,
            rank=rank,
            world_size=world_size,
            device=device,
            tp_cpu_group=tp_group.cpu_group,
            local_kv_ptr=local_kv_ptr,
            mc_kv_ptr=mc_kv_ptr,
            mc_obj_id=mc_obj_id,
            peer_kv_ptrs=peer_kv_ptrs,
            local_done_ptr=local_done_ptr,
            peer_done_ptrs=peer_done_ptrs,
            h_done_pinned=h_done_pinned,
            poll_stream=poll_stream,
        )
        logger.info(
            "Unified KV IPC Warm-Pull Sharded channel ready: mode=%s rank=%d/%d "
            "device=cuda:%d kv_bytes=%d mc_ptr=0x%x",
            mode,
            rank,
            world_size,
            device,
            storage_bytes,
            mc_kv_ptr,
        )
        return chan
    except Exception:
        logger.exception(
            "Failed to initialize sharded IPC warm-pull channel; staying on unicast"
        )
        return None
