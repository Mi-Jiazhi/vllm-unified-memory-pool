# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-host POSIX FD broker for NVLS multicast shareable handles.

NIXL registration carries only bytes; CUDA multicast POSIX FDs must move via
``SCM_RIGHTS`` on a Unix domain socket. Prefill and Decode already require
identical ``host_identity``, so a per-rank UDS under ``/tmp`` is enough.

Wire protocol (length-prefixed JSON + optional trailing SCM_RIGHTS FD):

* Prefill → Decode: ``{"op":"mc_fd","alloc_bytes":N}`` + MC FD
* Decode → Prefill: ``{"op":"added","tp_rank":R}``
* Prefill → Decode: ``{"op":"bind_go"}``
* Decode → Prefill: ``{"op":"bound","tp_rank":R}``
* either → peer: ``{"op":"error","reason":"..." }``
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_HDR = struct.Struct("!I")
_DEFAULT_TIMEOUT_S = 30.0


def nvls_socket_dir(host_identity: str) -> Path:
    h = hashlib.sha256(host_identity.encode("utf-8")).hexdigest()[:12]
    return Path(os.environ.get("UNIFIED_KV_NVLS_FD_DIR", f"/tmp/ukv_nvls_{h}"))


def decode_nvls_socket_path(
    host_identity: str,
    consumer_engine_id: str,
    tp_rank: int,
    producer_engine_id: str = "",
) -> Path:
    # Linux AF_UNIX sun_path is capped at 108 bytes; hash the long engine UUIDs
    # so the path stays ~45 bytes regardless of engine_id / host_identity length.
    directory = nvls_socket_dir(host_identity)
    directory.mkdir(parents=True, exist_ok=True)
    key = f"{consumer_engine_id}:{producer_engine_id}".encode("utf-8")
    tag = hashlib.sha256(key).hexdigest()[:16]
    return directory / f"{tag}_tp{int(tp_rank)}.sock"


def _send_msg(conn: socket.socket, payload: dict[str, Any], fd: int | None = None) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = _HDR.pack(len(body))
    conn.sendall(header + body)
    if fd is None:
        return
    # Linux stream sockets deliver SCM_RIGHTS reliably as its own one-byte
    # frame; bundling the FD with a multi-kilobyte JSON body often drops it.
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
            raw = bytes(cmsg_data[: struct.calcsize("i")])
            (fd,) = struct.unpack("i", raw)
            return int(fd)
    raise RuntimeError("NVLS FD message missing SCM_RIGHTS file descriptor")


def _recv_msg(conn: socket.socket, *, expect_fd: bool = False) -> tuple[dict[str, Any], int | None]:
    header = _recv_exact(conn, _HDR.size)
    (length,) = _HDR.unpack(header)
    if length <= 0 or length > 1 << 20:
        raise ValueError(f"NVLS FD message length out of range: {length}")
    body = _recv_exact(conn, length)
    payload = json.loads(body.decode("utf-8"))
    if not expect_fd or payload.get("op") == "error":
        return payload, None
    return payload, _recv_fd(conn)


@dataclass
class NvlsDecodeListener:
    """Decode-side acceptor: one connection from Prefill completes the handshake."""

    path: Path
    tp_rank: int
    alloc_bytes: int
    device: int
    staging_ptr: int
    ext: Any
    timeout_s: float = _DEFAULT_TIMEOUT_S

    def __post_init__(self) -> None:
        self._sock: socket.socket | None = None
        self._mc_obj_id: int | None = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._done = threading.Event()

    @property
    def mc_obj_id(self) -> int | None:
        return self._mc_obj_id

    @property
    def error(self) -> BaseException | None:
        return self._error

    def start_background(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.path))
        self._sock.listen(1)
        self._sock.settimeout(self.timeout_s)
        self._thread = threading.Thread(
            target=self._serve_one,
            name=f"ukv-nvls-fd-tp{self.tp_rank}",
            daemon=True,
        )
        self._thread.start()

    def wait(self, timeout: float | None = None) -> int:
        ok = self._done.wait(timeout if timeout is not None else self.timeout_s)
        if not ok:
            raise TimeoutError(
                f"NVLS Decode listener tp{self.tp_rank} timed out on {self.path}"
            )
        if self._error is not None:
            raise RuntimeError(
                f"NVLS Decode listener tp{self.tp_rank} failed"
            ) from self._error
        if self._mc_obj_id is None:
            raise RuntimeError("NVLS Decode listener finished without mc_obj_id")
        return int(self._mc_obj_id)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                pass

    def _serve_one(self) -> None:
        assert self._sock is not None
        conn: socket.socket | None = None
        try:
            conn, _ = self._sock.accept()
            conn.settimeout(self.timeout_s)
            msg, mc_fd = _recv_msg(conn, expect_fd=True)
            if msg.get("op") != "mc_fd":
                raise RuntimeError(f"expected mc_fd, got {msg!r}")
            alloc_bytes = int(msg["alloc_bytes"])
            if alloc_bytes != int(self.alloc_bytes):
                raise RuntimeError(
                    f"NVLS alloc_bytes mismatch: local {self.alloc_bytes} "
                    f"vs prefill {alloc_bytes}"
                )
            assert mc_fd is not None
            mc_obj_id = int(
                self.ext.nvls_import_multicast(mc_fd, alloc_bytes, self.device)
            )
            try:
                os.close(mc_fd)
            except OSError:
                pass
            # Export Decode's VMM staging physical handle so Prefill's MPS child
            # can map unicast fallback staging (cudaIpcGetMemHandle rejects VMM).
            phys_fd = int(self.ext.export_vmm_fd(int(self.staging_ptr)))
            try:
                _send_msg(
                    conn,
                    {"op": "added", "tp_rank": int(self.tp_rank)},
                    fd=phys_fd,
                )
            finally:
                try:
                    os.close(phys_fd)
                except OSError:
                    pass
            go, _ = _recv_msg(conn, expect_fd=False)
            if go.get("op") != "bind_go":
                raise RuntimeError(f"expected bind_go, got {go!r}")
            self.ext.nvls_bind_staging(mc_obj_id, int(self.staging_ptr))
            _send_msg(conn, {"op": "bound", "tp_rank": int(self.tp_rank)})
            self._mc_obj_id = mc_obj_id
        except BaseException as exc:  # noqa: BLE001 — surface on wait()
            self._error = exc
            logger.exception(
                "Unified KV NVLS Decode FD listener tp%s failed", self.tp_rank
            )
            if conn is not None:
                try:
                    _send_msg(conn, {"op": "error", "reason": str(exc)})
                except OSError:
                    pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            self._done.set()


def prefill_distribute_mc_fd(
    *,
    socket_paths: Iterable[tuple[int, Path]],
    mc_fd: int,
    alloc_bytes: int,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> dict[int, int]:
    """Push one MC FD to every Decode TP listener, collect their VMM phys FDs,
    then run the bind barrier. Caller owns the returned ``tp_rank -> phys_fd``."""
    paths = list(socket_paths)
    conns: list[tuple[int, socket.socket]] = []
    phys_fds: dict[int, int] = {}
    ok = False
    try:
        for tp_rank, path in paths:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.settimeout(timeout_s)
            deadline = timeout_s
            # Decode may still be binding the listen socket; retry briefly.
            import time

            start = time.monotonic()
            while True:
                try:
                    conn.connect(str(path))
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if time.monotonic() - start > deadline:
                        raise
                    time.sleep(0.05)
            _send_msg(conn, {"op": "mc_fd", "alloc_bytes": int(alloc_bytes)}, fd=mc_fd)
            conns.append((tp_rank, conn))

        for tp_rank, conn in conns:
            msg, phys_fd = _recv_msg(conn, expect_fd=True)
            if msg.get("op") == "error":
                raise RuntimeError(
                    f"Decode tp{tp_rank} rejected MC FD: {msg.get('reason')}"
                )
            if msg.get("op") != "added" or int(msg.get("tp_rank", -1)) != tp_rank:
                raise RuntimeError(f"unexpected added ack from tp{tp_rank}: {msg!r}")
            assert phys_fd is not None
            phys_fds[int(tp_rank)] = int(phys_fd)

        for _tp_rank, conn in conns:
            _send_msg(conn, {"op": "bind_go"})

        for tp_rank, conn in conns:
            msg, _ = _recv_msg(conn, expect_fd=False)
            if msg.get("op") == "error":
                raise RuntimeError(
                    f"Decode tp{tp_rank} bind failed: {msg.get('reason')}"
                )
            if msg.get("op") != "bound" or int(msg.get("tp_rank", -1)) != tp_rank:
                raise RuntimeError(f"unexpected bound ack from tp{tp_rank}: {msg!r}")
        ok = True
        return phys_fds
    finally:
        for _tp_rank, conn in conns:
            try:
                conn.close()
            except OSError:
                pass
        if not ok:
            for fd in phys_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
