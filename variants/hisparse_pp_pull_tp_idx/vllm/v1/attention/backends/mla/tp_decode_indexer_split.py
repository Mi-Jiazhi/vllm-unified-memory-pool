from __future__ import annotations

import contextlib
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

_HDR = struct.Struct("!I")


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _parse_pos_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
        return v if v > 0 else default
    except ValueError:
        return default


def indexer_batch_split_enabled() -> bool:
    if os.environ.get("VLLM_INDEXER_TP_DECODE_BATCH_SPLIT", "").strip() != "":
        return _parse_bool("VLLM_INDEXER_TP_DECODE_BATCH_SPLIT", False)
    return _parse_bool("UNIFIED_KV_INDEXER_BATCH_SPLIT", False)


def indexer_batch_split_min_reqs() -> int:
    if os.environ.get("VLLM_INDEXER_TP_DECODE_BATCH_SPLIT_MIN_REQS", "").strip() != "":
        return _parse_pos_int("VLLM_INDEXER_TP_DECODE_BATCH_SPLIT_MIN_REQS", 2)
    return _parse_pos_int("UNIFIED_KV_INDEXER_BATCH_SPLIT_MIN_REQS", 2)


def indexer_p2p_allgather_enabled() -> bool:
    return _parse_bool("VLLM_INDEXER_TP_DECODE_P2P_ALLGATHER", True)


def _send_msg(
    conn: socket.socket, payload: dict[str, Any], fd: int | None = None
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    conn.sendall(_HDR.pack(len(body)) + body)
    if fd is None:
        return
    conn.sendmsg(
        [b"\x01"],
        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", int(fd)))],
    )


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < nbytes:
        part = conn.recv(nbytes - got)
        if not part:
            raise ConnectionError("NVLS FD socket closed mid-message")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _recv_fd(conn: socket.socket) -> int:
    flags = socket.MSG_CMSG_CLOEXEC if hasattr(socket, "MSG_CMSG_CLOEXEC") else 0
    data, ancdata, _flags, _addr = conn.recvmsg(1, socket.CMSG_SPACE(4), flags)
    if not data:
        raise ConnectionError("NVLS FD socket closed while waiting for SCM_RIGHTS")
    for level, typ, cmsg_data in ancdata:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            (fd,) = struct.unpack("i", bytes(cmsg_data[: struct.calcsize("i")]))
            return int(fd)
    raise RuntimeError("NVLS FD message missing SCM_RIGHTS file descriptor")


def _recv_msg(
    conn: socket.socket, *, expect_fd: bool = False
) -> tuple[dict[str, Any], int | None]:
    (length,) = _HDR.unpack(_recv_exact(conn, _HDR.size))
    if length <= 0 or length > (1 << 20):
        raise ValueError(f"NVLS FD message length out of range: {length}")
    payload = json.loads(_recv_exact(conn, length).decode("utf-8"))
    if not expect_fd or payload.get("op") == "error":
        return payload, None
    return payload, _recv_fd(conn)


@dataclass
class _P2pAgChannel:
    ext: Any
    rank: int
    world_size: int
    device: int
    local_ptr: int
    peer_ptrs: list[int]
    max_elems: int
    mc_payload_ptr: int = 0
    local_payload_ptr: int = 0
    vmm_tensor: torch.Tensor | None = None
    mc_obj_id: int = 0


_CHANNELS: dict[int, _P2pAgChannel | None] = {}
_EXT_LOADED = False
_EXT_MOD: Any = None


def _load_ext() -> Any:
    global _EXT_LOADED, _EXT_MOD
    if _EXT_LOADED:
        return _EXT_MOD
    _EXT_LOADED = True
    try:
        import tp_indexer_nvls_ag as ext

        _EXT_MOD = ext
    except Exception as exc:
        logger.warning(
            "tp_indexer_nvls_ag extension unavailable (%s); "
            "Decode TP Batch-Split Indexer will use NCCL all_gather fallback.",
            exc,
        )
        _EXT_MOD = None
    return _EXT_MOD


def _setup_nvls_payload(
    ext: Any,
    tp_group: Any,
    rank: int,
    world_size: int,
    device: int,
) -> tuple[torch.Tensor | None, int, int, int]:
    if (
        os.environ.get("VLLM_INDEXER_TP_DECODE_NVLS_MULTIMEM", "1") == "0"
        or not bool(ext.nvls_supported(device))
    ):
        return None, 0, 0, 0

    payload_bytes = int(ext.nvls_payload_bytes())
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
                f"/tmp/tp_idx_nvls_ag_{os.getpid()}_{id(tp_group) & 0xFFFF}.sock"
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
                                raise RuntimeError(f"bad ack: {ack!r}")
                        finally:
                            conn.close()
                except BaseException as exc:  # noqa: BLE001
                    srv_err.append(exc)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(int(mc_fd))

            srv_thread = threading.Thread(
                target=_serve_fds, name="tp-idx-nvls-fd", daemon=True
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
                raise TimeoutError("NVLS FD server timed out")
        else:
            meta = [None, None]
            dist.broadcast_object_list(
                meta, src=tp_group.ranks[0], group=tp_group.cpu_group
            )
            r_sock_path = str(meta[0])
            r_alloc_bytes = int(meta[1])
            if r_alloc_bytes != int(alloc_bytes):
                raise RuntimeError(
                    f"NVLS alloc_bytes mismatch: {alloc_bytes} vs {r_alloc_bytes}"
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
                    raise RuntimeError(f"unexpected mc_fd msg: {msg!r}")
                mc_obj_id = int(
                    ext.nvls_import_multicast(int(mc_fd), r_alloc_bytes, device, True)
                )
                with contextlib.suppress(OSError):
                    os.close(int(mc_fd))
                _send_msg(conn, {"op": "ok"})
            finally:
                conn.close()

        dist.barrier(group=tp_group.cpu_group)
        ext.nvls_bind_staging(mc_obj_id, local_payload_ptr)
        dist.barrier(group=tp_group.cpu_group)
        mc_payload_ptr = int(ext.nvls_map_multicast(mc_obj_id, device))
        dist.barrier(group=tp_group.cpu_group)
        return vmm_tensor, mc_obj_id, mc_payload_ptr, local_payload_ptr
    except Exception:
        logger.exception(
            "NVLS multicast payload setup for TP decode indexer failed; "
            "falling back to unicast P2P slots"
        )
        return None, 0, 0, 0
    finally:
        if srv_sock is not None:
            with contextlib.suppress(OSError):
                srv_sock.close()
        if sock_path is not None and sock_path.exists():
            with contextlib.suppress(OSError):
                sock_path.unlink()


def ensure_nvls_p2p_allgather(tp_group: Any) -> _P2pAgChannel | None:
    key = id(tp_group)
    if key in _CHANNELS:
        return _CHANNELS[key]

    world_size = int(getattr(tp_group, "world_size", 1))
    rank = int(getattr(tp_group, "rank_in_group", 0))
    if world_size <= 1 or not indexer_p2p_allgather_enabled():
        _CHANNELS[key] = None
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    ext = _load_ext()
    if ext is None:
        _CHANNELS[key] = None
        return None

    try:
        device = int(torch.cuda.current_device())
        region_bytes = int(ext.region_bytes())
        max_elems = int(ext.max_elems())
        local_ptr = int(ext.alloc_device(region_bytes, device))
        handle, offset, _ = ext.export_region(local_ptr)
        my_info = {
            "host": socket.gethostname(),
            "device": device,
            "handle": bytes(handle),
            "offset": int(offset),
        }
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, my_info, group=tp_group.cpu_group)

        hosts = {g["host"] for g in gathered if g is not None}
        if len(hosts) != 1 or any(g is None for g in gathered):
            ext.free_device(local_ptr)
            _CHANNELS[key] = None
            return None

        peer_ptrs: list[int] = [0] * world_size
        peer_ptrs[rank] = local_ptr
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

        chan = _P2pAgChannel(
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
        )
        _CHANNELS[key] = chan
        logger.info(
            "TP Decode Batch-Split Indexer NVLS/P2P channel ready: rank=%d/%d "
            "device=%d nvls_multimem=%s max_elems=%d",
            rank,
            world_size,
            device,
            bool(mc_payload_ptr and local_payload_ptr),
            max_elems,
        )
        return chan
    except Exception:
        logger.exception(
            "Failed to initialize TP Decode Indexer NVLS/P2P channel; "
            "falling back to NCCL"
        )
        _CHANNELS[key] = None
        return None


def compute_decode_tp_shard(
    batch_size: int,
    rank: int,
    world_size: int,
    min_reqs: int,
    enabled: bool = True,
) -> tuple[int, int, bool]:
    if not enabled or world_size <= 1 or batch_size < min_reqs:
        return 0, batch_size, False
    base, rem = divmod(batch_size, world_size)
    if rank < rem:
        start = rank * (base + 1)
        end = start + base + 1
    else:
        start = rem * (base + 1) + (rank - rem) * base
        end = start + base
    return start, end, True


def allgather_topk_with_fallback(
    bcast_buf: torch.Tensor,
    *,
    batch_size: int,
    next_n: int,
    req_start: int,
    req_end: int,
    tp_group: Any,
) -> None:
    row_width = int(bcast_buf.shape[1])
    tok_start = req_start * next_n
    tok_end = req_end * next_n
    local_rows = tok_end - tok_start

    chan = _CHANNELS.get(id(tp_group))
    if chan is None and not torch.cuda.is_current_stream_capturing():
        chan = ensure_nvls_p2p_allgather(tp_group)

    if (
        chan is not None
        and bcast_buf.is_cuda
        and bcast_buf.is_contiguous()
        and bcast_buf.dtype == torch.int32
        and bcast_buf.numel() <= chan.max_elems
    ):
        chan.ext.p2p_allgather_i32(
            bcast_buf,
            int(tok_start * row_width),
            int(local_rows * row_width),
            chan.rank,
            chan.world_size,
            chan.local_ptr,
            chan.peer_ptrs,
            chan.mc_payload_ptr,
            chan.local_payload_ptr,
        )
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
