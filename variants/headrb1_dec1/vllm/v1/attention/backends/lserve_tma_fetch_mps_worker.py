# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MPS client process for the LServe Unified-KV persistent TMA worker."""

from __future__ import annotations

import os
import traceback
from multiprocessing.connection import Connection
from typing import Any

import torch

from vllm.distributed.device_communicators.cuda_wrapper import (
    CudaRTLibrary,
    cudaIpcMemHandle_t,
)
from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension


def _ipc_handle_from_bytes(handle: bytes) -> cudaIpcMemHandle_t:
    return cudaIpcMemHandle_t.from_buffer_copy(handle)


def _open_ipc_handle(lib: CudaRTLibrary, handle: bytes) -> int:
    return lib.cudaIpcOpenMemHandle(_ipc_handle_from_bytes(handle)).value


def _require_mps_environment() -> None:
    pipe_dir = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if not pipe_dir:
        raise RuntimeError(
            "LServe PK MPS worker requires CUDA_MPS_PIPE_DIRECTORY to be set."
        )
    if not os.path.isdir(pipe_dir):
        raise RuntimeError(
            "LServe PK MPS worker CUDA_MPS_PIPE_DIRECTORY does not exist: "
            f"{pipe_dir!r}."
        )


def _run_init(conn: Connection, payload: dict[str, Any]) -> None:
    _require_mps_environment()
    prefill_device = int(payload["prefill_device"])
    torch.cuda.set_device(prefill_device)

    lib = CudaRTLibrary()
    lib.cudaSetDevice(prefill_device)
    ext = _load_extension()

    control_payload = payload["control_payload"]
    decode_payload = payload["decode_payload"]

    control_base = _open_ipc_handle(lib, control_payload["handle"])
    signal_ptr = control_base + int(control_payload["signal_in_offset"])
    request_ptr = control_base + int(control_payload["request_buffer_offset"])

    decode_base = _open_ipc_handle(lib, decode_payload["handle"])
    staging_ptr = decode_base + int(decode_payload["staging_offset"])
    completion_ptr = decode_base + int(decode_payload["completion_signal_offset"])

    opened_segments: dict[int, int] = {}
    for segment in payload["kv_segments"]:
        segment_id = int(segment["segment_id"])
        opened_segments[segment_id] = _open_ipc_handle(lib, segment["handle"])

    kv_ptrs: list[int] = []
    kv_bytes: list[int] = []
    page_bytes: list[int] = []
    for layer in payload["kv_layers"]:
        segment_id = int(layer["segment_id"])
        if segment_id not in opened_segments:
            raise RuntimeError(
                f"LServe PK MPS worker missing segment_id={segment_id}."
            )
        kv_ptrs.append(opened_segments[segment_id] + int(layer["tensor_offset"]))
        kv_bytes.append(int(layer["tensor_num_bytes"]))
        page_bytes.append(int(layer["page_bytes"]))

    ext.init_prefill_worker_ipc_raw(
        kv_ptrs,
        kv_bytes,
        page_bytes,
        prefill_device,
        int(payload.get("decode_device", -1)),
        int(payload["max_pages_per_request"]),
        staging_ptr,
        completion_ptr,
        signal_ptr,
        request_ptr,
        int(payload["max_miss_pages"]),
        [int(v) for v in payload["layer_to_group"]],
        int(payload["num_sms"]),
        int(payload["block_threads"]),
    )
    conn.send({
        "type": "ready",
        "segments": len(opened_segments),
        "layers": len(kv_ptrs),
    })


def _run_dummy_init(conn: Connection, payload: dict[str, Any]) -> None:
    _require_mps_environment()
    prefill_device = int(payload["prefill_device"])
    torch.cuda.set_device(prefill_device)

    lib = CudaRTLibrary()
    lib.cudaSetDevice(prefill_device)
    _load_extension().init_dummy_resident_worker(
        prefill_device,
        int(payload["num_blocks"]),
        int(payload["block_threads"]),
        int(payload["smem_bytes"]),
        int(payload["spin_iters"]),
        int(payload["sleep_ns"]),
        int(payload["mode"]),
    )
    conn.send({
        "type": "ready",
        "dummy": True,
    })


def _install_slot(payload: dict[str, Any]) -> None:
    ext = _load_extension()
    block_ids = torch.tensor(
        payload["block_ids"],
        dtype=torch.int32,
        device="cpu",
    )
    ext.pk_install_request_slot(
        int(payload["slot"]),
        int(payload["group_idx"]),
        int(payload["epoch"]),
        block_ids,
    )


def run_mps_worker_main(conn: Connection) -> None:
    """Run the blocking MPS worker command loop.

    The parent process owns all high-level orchestration. This child only opens
    IPC handles, launches the raw persistent kernel, applies request-slot table
    updates, and shuts down on command. Any error is reported to the parent and
    then re-raised so process liveness reflects worker health.
    """
    try:
        init_msg = conn.recv()
        init_cmd = init_msg.get("cmd")
        if init_cmd == "init":
            _run_init(conn, init_msg["payload"])
        elif init_cmd == "init_dummy":
            _run_dummy_init(conn, init_msg["payload"])
        else:
            raise RuntimeError(
                "LServe PK MPS worker expected initial 'init' or "
                "'init_dummy' command, got "
                f"{init_msg!r}."
            )

        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "install_slot":
                _install_slot(msg)
                conn.send({"type": "ack", "cmd": cmd})
            elif cmd == "health":
                conn.send({"type": "health", "ok": True})
            elif cmd == "shutdown":
                _load_extension().shutdown_worker()
                conn.send({"type": "ack", "cmd": cmd})
                return
            else:
                raise RuntimeError(f"Unknown LServe PK MPS worker command: {cmd!r}")
    except BaseException as exc:
        try:
            conn.send({
                "type": "error",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        raise
