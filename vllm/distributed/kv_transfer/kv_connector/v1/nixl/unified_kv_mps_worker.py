# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MPS client process for the Unified KV compact miss-page peer fetch (§9).

The persistent copy engine never retires, and CUDA serializes allocation and
device-wide synchronization against resident kernels. Hosting the engine in the
Prefill worker process would therefore block that process's own allocator, not
just its streams. The engine consequently lives in a dedicated CUDA MPS client:
this module is that client's whole program.

The parent keeps all orchestration. This child only opens IPC regions, launches
the four persistent CTAs, applies low-frequency request-table updates, and shuts
down on command. Per-layer fetches never traverse the pipe.
"""

from __future__ import annotations

import contextlib
import os
import traceback
from multiprocessing.connection import Connection
from typing import Any

import torch

# Notification kinds exchanged over the NIXL side channel before any GPU state
# is shared. Negotiation lives in the parent; the names are defined here
# because this module is the component they describe.
UKV_GPU_REGISTER = b"UKV_GPU_REGISTER:"
UKV_GPU_READY = b"UKV_GPU_READY:"
UKV_GPU_REJECT = b"UKV_GPU_REJECT:"
UKV_GPU_FAULT = b"UKV_GPU_FAULT:"

# Bumped whenever the shared FetchRequest/FetchControl layout or the geometry
# contract changes. Both sides compare it during registration, so a mismatched
# build is rejected before any handle is opened.
# 2: FetchRequest.reserved became staging_slot_base (double-buffered staging).
UKV_PEER_FETCH_ABI_VERSION = 2

_extension = None


def load_extension():
    """Load the prebuilt peer-fetch CUDA extension.

    Build it with the repository interpreter::

        cd csrc/unified_kv_peer_fetch && ../../.vllm/bin/python setup.py install
    """
    global _extension
    if _extension is not None:
        return _extension

    candidates = (
        "vllm._unified_kv_peer_fetch_C",
        "unified_kv_peer_fetch",
    )
    errors: list[str] = []
    for name in candidates:
        try:
            module = __import__(name, fromlist=["*"])
        except ImportError as error:
            errors.append(f"{name}: {error}")
            continue
        ext = getattr(module, "unified_kv_peer_fetch", module)
        _validate_extension_abi(ext)
        _extension = ext
        return ext

    raise RuntimeError(
        "unified_kv_peer_fetch CUDA extension not found ("
        + "; ".join(errors)
        + "). Build it with: cd csrc/unified_kv_peer_fetch && "
        "../../.vllm/bin/python setup.py install"
    )


def _validate_extension_abi(ext) -> None:
    """Fail at load time rather than deep inside a decode layer."""
    required = (
        "alloc_device",
        "free_device",
        "export_region",
        "open_region",
        "close_region",
        "control_bytes",
        "request_bytes",
        "max_batch_requests",
        "max_miss_pages",
        "has_tma",
        "build_and_publish_plan",
        "map_staging_token_indices",
        "wait_request_slot",
        "wait_completion",
        "read_control",
        "prefill_start_worker",
        "prefill_install_request",
        "prefill_remove_request",
        "prefill_stop_worker",
        "prefill_worker_running",
    )
    missing = [name for name in required if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(
            "unified_kv_peer_fetch extension ABI is outdated; missing "
            f"{missing}. Rebuild it with: cd csrc/unified_kv_peer_fetch && "
            "../../.vllm/bin/python setup.py install"
        )


def require_mps_environment() -> None:
    pipe_dir = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if not pipe_dir:
        raise RuntimeError(
            "Unified KV peer fetch requires CUDA_MPS_PIPE_DIRECTORY to be set; "
            "the copy engine must run as an MPS client so its persistent CTAs "
            "share the Prefill GPU instead of monopolizing it."
        )
    if not os.path.isdir(pipe_dir):
        raise RuntimeError(
            "Unified KV peer fetch CUDA_MPS_PIPE_DIRECTORY does not exist: "
            f"{pipe_dir!r}."
        )
    # Setting the env var is not enough: when no control daemon is listening,
    # CUDA context creation silently falls back to a plain (non-MPS) context
    # and the persistent engine time-slices against the prefill kernels,
    # which shows up as multi-ms wait_completion spins. The daemon's presence
    # is observable via the "control" socket it creates in the pipe dir.
    control_socket = os.path.join(pipe_dir, "control")
    if not os.path.exists(control_socket):
        raise RuntimeError(
            "Unified KV peer fetch found CUDA_MPS_PIPE_DIRECTORY but no MPS "
            f"control socket at {control_socket!r}; the MPS control daemon is "
            "not running, so this process would NOT become an MPS client. "
            "Start it first, e.g.: CUDA_MPS_PIPE_DIRECTORY="
            f"{pipe_dir} nvidia-cuda-mps-control -d"
        )


def check_prefill_capabilities(
    prefill_device: int,
    decode_device: int,
    *,
    require_tma: bool,
) -> dict[str, Any]:
    """Validate everything §9 step 3 requires before any handle is opened.

    Returns the observed capability record so the parent can log it verbatim
    and so a rejection carries the reason rather than just a failure.
    """
    require_mps_environment()
    visible = torch.accelerator.device_count()
    if not 0 <= prefill_device < visible:
        raise RuntimeError(
            f"prefill_device {prefill_device} is outside the {visible} visible devices."
        )
    if not 0 <= decode_device < visible:
        raise RuntimeError(
            f"decode_device {decode_device} is outside the {visible} visible devices."
        )

    major, minor = torch.cuda.get_device_capability(prefill_device)
    if (major, minor) < (9, 0):
        raise RuntimeError(
            "Unified KV peer fetch requires SM90 or newer on the Prefill GPU, "
            f"found {major}.{minor}."
        )
    if require_tma and major < 9:
        raise RuntimeError(f"TMA copy requires SM90+, found {major}.{minor}.")

    peer_access = True
    if prefill_device != decode_device:
        peer_access = torch.cuda.can_device_access_peer(prefill_device, decode_device)
        if not peer_access:
            raise RuntimeError(
                f"No peer access from device {prefill_device} to "
                f"{decode_device}; the copy engine writes decode staging "
                "directly."
            )

    return {
        "prefill_device": prefill_device,
        "decode_device": decode_device,
        "compute_capability": f"{major}.{minor}",
        "peer_access": peer_access,
        "nvlink": _nvlink_between(prefill_device, decode_device),
        "abi_version": UKV_PEER_FETCH_ABI_VERSION,
    }


def _nvlink_between(prefill_device: int, decode_device: int) -> bool:
    """Best-effort NVLink probe; peer access is the hard requirement."""
    if prefill_device == decode_device:
        return True
    try:
        from vllm.third_party import pynvml

        pynvml.nvmlInit()
        try:
            source = pynvml.nvmlDeviceGetHandleByIndex(prefill_device)
            target = pynvml.nvmlDeviceGetHandleByIndex(decode_device)
            status = pynvml.nvmlDeviceGetP2PStatus(
                source, target, pynvml.NVML_P2P_CAPS_INDEX_NVLINK
            )
            return status == pynvml.NVML_P2P_STATUS_OK
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return False


def _run_init(conn: Connection, payload: dict[str, Any]) -> dict[bytes, int]:
    """Open the shared regions, launch the engine, and report readiness.

    Returns the opened allocation bases so shutdown can close exactly what it
    opened.
    """
    abi = int(payload.get("abi_version", -1))
    if abi != UKV_PEER_FETCH_ABI_VERSION:
        raise RuntimeError(
            f"Unified KV peer fetch ABI mismatch: parent {abi}, child "
            f"{UKV_PEER_FETCH_ABI_VERSION}."
        )

    prefill_device = int(payload["prefill_device"])
    decode_device = int(payload["decode_device"])
    use_tma = bool(payload.get("use_tma", False))
    capabilities = check_prefill_capabilities(
        prefill_device, decode_device, require_tma=use_tma
    )

    torch.accelerator.set_device_index(prefill_device)
    ext = load_extension()
    if int(ext.control_bytes()) != int(payload["control_bytes"]):
        raise RuntimeError(
            "FetchControl size disagrees between parent and child: "
            f"{payload['control_bytes']} vs {ext.control_bytes()}."
        )
    if int(ext.request_bytes()) != int(payload["request_bytes"]):
        raise RuntimeError(
            "FetchRequest size disagrees between parent and child: "
            f"{payload['request_bytes']} vs {ext.request_bytes()}."
        )
    if use_tma and not ext.has_tma():
        raise RuntimeError(
            "TMA was requested but this extension was built without it; "
            "rebuild for sm_90 or run with the vector path."
        )

    # Regions are described as allocation handle + byte offset, so one opened
    # base can serve several regions carved out of it.
    opened: dict[bytes, int] = {}

    def resolve(region: dict[str, Any]) -> int:
        handle = region["handle"]
        base = opened.get(handle)
        if base is None:
            base = int(ext.open_region(handle, 0, prefill_device))
            opened[handle] = base
        return base + int(region["offset"])

    control_ptr = resolve(payload["control"])
    request_ptr = resolve(payload["request"])
    staging_ptr = resolve(payload["staging"])
    packed_ptr = resolve(payload["packed"])

    ext.prefill_start_worker(
        prefill_device=prefill_device,
        decode_device=decode_device,
        control_ptr=control_ptr,
        request_ptr=request_ptr,
        staging_ptr=staging_ptr,
        staging_bytes=int(payload["staging_bytes"]),
        packed_ptr=packed_ptr,
        packed_bytes=int(payload["packed_bytes"]),
        layer_offsets=[int(v) for v in payload["layer_offsets"]],
        frame_stride_bytes=int(payload["frame_stride_bytes"]),
        payload_bytes=int(payload["payload_bytes"]),
        destination_slot_bytes=int(payload["destination_slot_bytes"]),
        max_requests=int(payload["max_requests"]),
        max_pages_per_request=int(payload["max_pages_per_request"]),
        use_tma=use_tma,
        # Pipelined copy modes are TMA-only; a non-sm90 pairing falls back
        # to the legacy synchronous loop rather than faulting at start.
        copy_mode=int(payload.get("copy_mode", 0)) if use_tma else 0,
    )
    conn.send(
        {
            "type": "ready",
            "pid": os.getpid(),
            "use_tma": use_tma,
            "opened_allocations": len(opened),
            "persistent_ctas": int(ext.persistent_ctas()),
            "capabilities": capabilities,
        }
    )
    return opened


def _install_request(ext, msg: dict[str, Any]) -> int:
    rows = torch.tensor(msg["block_rows"], dtype=torch.int32, device="cpu")
    return int(ext.prefill_install_request(int(msg["prefill_request_id"]), rows))


def run_mps_worker_main(conn: Connection) -> None:
    """Run the blocking MPS worker command loop.

    Any failure is forwarded to the parent and then re-raised, so process
    liveness reflects engine health: once the parent has sent
    ``UKV_GPU_READY`` there is no fallback path, and a dead child must be
    visible as a dead process rather than a silently idle one.
    """
    ext = None
    opened: dict[bytes, int] = {}
    try:
        init_msg = conn.recv()
        if init_msg.get("cmd") != "init":
            raise RuntimeError(f"expected an initial 'init' command, got {init_msg!r}")
        opened = _run_init(conn, init_msg["payload"])
        ext = load_extension()

        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "install_request":
                evicted = _install_request(ext, msg)
                conn.send({"type": "ack", "cmd": cmd, "evicted": evicted})
            elif cmd == "remove_request":
                removed = bool(
                    ext.prefill_remove_request(int(msg["prefill_request_id"]))
                )
                conn.send({"type": "ack", "cmd": cmd, "removed": removed})
            elif cmd == "health":
                conn.send(
                    {
                        "type": "health",
                        "ok": bool(ext.prefill_worker_running()),
                        "installed": int(ext.prefill_installed_count()),
                    }
                )
            elif cmd == "read_control":
                conn.send(
                    {
                        "type": "control",
                        "state": list(ext.read_control(int(msg["control_ptr"]))),
                    }
                )
            elif cmd == "shutdown":
                ext.prefill_stop_worker()
                for base in opened.values():
                    ext.close_region(base)
                opened = {}
                conn.send({"type": "ack", "cmd": cmd})
                return
            else:
                raise RuntimeError(f"unknown peer fetch worker command: {cmd!r}")
    except BaseException as error:
        # The parent learns of the failure through the pipe if it still can, but
        # stopping the resident engine matters more than reporting.
        with contextlib.suppress(Exception):
            conn.send(
                {
                    "type": "error",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
        if ext is not None:
            with contextlib.suppress(Exception):
                if ext.prefill_worker_running():
                    ext.prefill_stop_worker()
        raise
