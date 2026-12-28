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
import json
import os
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Notification kinds exchanged over the NIXL side channel before any GPU state
# is shared. Negotiation lives in the parent; the names are defined here
# because this module is the component they describe.
UKV_GPU_REGISTER = b"UKV_GPU_REGISTER:"
UKV_GPU_READY = b"UKV_GPU_READY:"
UKV_GPU_REJECT = b"UKV_GPU_REJECT:"
UKV_GPU_FAULT = b"UKV_GPU_FAULT:"
UKV_GPU_OWNER_BIND = b"UKV_GPU_OWNER_BIND:"
UKV_GPU_OWNER_BOUND = b"UKV_GPU_OWNER_BOUND:"
UKV_GPU_OWNER_REJECT = b"UKV_GPU_OWNER_REJECT:"
UKV_WARM_DONE = b"UKV_WARM_DONE:"
UKV_WARM_ACK = b"UKV_WARM_ACK:"
UKV_WARM_REJECT = b"UKV_WARM_REJECT:"

# Bumped whenever the shared FetchRequest/FetchControl layout or the geometry
# contract changes. Both sides compare it during registration, so a mismatched
# build is rejected before any handle is opened.
# 2: FetchRequest.reserved became staging_slot_base (double-buffered staging).
# 3: conservation writeback engine args and payload fields.
# 4: FetchRequest.row_masks (copy_mode 9); READY reports the copy mode.
# 5: FetchRequest.staging_rows (token-addressed staging); the engine takes the
#    page's row layout; READY reports the row layout and staging addressing.
# 6: producer-APC eviction ring entries carry the conserved layer ordinal
#    above a 26-bit block id.
UKV_PEER_FETCH_ABI_VERSION = 6

_extension = None
_launch_info: dict[str, Any] = {}


def _writeback_timing_options() -> dict[str, int]:
    if not os.environ.get("UNIFIED_KV_WRITEBACK_TIMING_DIR"):
        return {}
    capacity = int(os.environ.get("UNIFIED_KV_WRITEBACK_TIMING_CAPACITY", "65536"))
    if not 1 <= capacity <= 65536:
        raise ValueError("writeback timing capacity must be in [1, 65536]")
    return {"writeback_timing_capacity": capacity}


def _dump_writeback_timing(ext) -> None:
    directory = os.environ.get("UNIFIED_KV_WRITEBACK_TIMING_DIR")
    if not directory:
        return
    result = ext.prefill_writeback_timing()
    temporary = None
    try:
        result["pid"] = os.getpid()
        result["exported_at_ns"] = time.time_ns()
        result["launch"] = dict(_launch_info)
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        filename = (
            f"prefill-{result['prefill_device']}-decode-{result['decode_device']}"
            f"-pid-{os.getpid()}.json"
        )
        temporary = target / (filename + ".tmp")
        with temporary.open("w") as output:
            json.dump(result, output, separators=(",", ":"))
        temporary.replace(target / filename)
    except (OSError, TypeError, ValueError):
        logger.warning(
            "Failed to write Unified KV writeback timing to %s",
            directory,
            exc_info=True,
        )
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)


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
        "writeback_descriptor_bytes",
        "writeback_entry_bytes",
        "writeback_max_entries",
        "max_batch_requests",
        "max_miss_pages",
        "has_tma",
        "build_and_publish_plan",
        "map_staging_token_indices",
        "wait_request_slot",
        "wait_completion",
        "read_control",
        "publish_writeback_descriptor",
        "read_writeback_descriptors",
        "prefill_start_worker",
        "prefill_install_request",
        "prefill_remove_request",
        "prefill_mark_pages_decode",
        # Also marks the build whose APC ring entries carry the layer ordinal.
        "prefill_request_rows",
        "prefill_stop_worker",
        "prefill_worker_running",
        "row_metadata_stats",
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


def use_candidate_rows(
    requested: str | None, copy_mode: int, row_layout, ext_has_candidate: bool
) -> bool:
    """Whether the copy engine runs the candidate row engine (A2 v42).

    It exists for copy_mode 9 on DeepSeek V4 pages only, the only pages the
    producer host sends ``auto`` for. ``auto`` and ``candidate`` refuse to
    start without it; ``production`` (or a parent that predates the choice)
    never takes it.
    """
    if requested not in ("auto", "candidate"):
        return False
    if copy_mode != 9 or row_layout is None:
        if requested == "auto":
            return False
        raise RuntimeError(
            "UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate needs copy_mode 9 on "
            f"DeepSeek V4 pages; resolved copy_mode {copy_mode}"
        )
    if not ext_has_candidate:
        raise RuntimeError(
            f"UNIFIED_KV_PEER_FETCH_ROW_ENGINE={requested} needs the A2 v42 row "
            "engine, which this unified_kv_peer_fetch extension was built "
            "without; rebuild and install it from this tree"
        )
    return True


def _run_init(
    conn: Connection,
    payload: dict[str, Any],
    shared_opened: dict[bytes, int] | None = None,
) -> dict[bytes, int]:
    global _launch_info
    _launch_info = {
        "conserve_pool": bool(payload.get("conserve_pool", False)),
        "writeback_enabled": bool(payload.get("writeback_enabled", False)),
        "writeback_descriptor_slots": int(payload.get("writeback_descriptor_slots", 0)),
        "writeback_entries_per_desc": int(payload.get("writeback_entries_per_desc", 0)),
        "writeback_scratch_pages": int(payload.get("writeback_scratch_pages", 0)),
        "row_metadata_max_bytes": int(payload.get("row_metadata_max_bytes", 0)),
    }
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

    # Wait: check if torch.cuda.mem_get_info(decode_device) creates a context on decode_device!
    # Do NOT touch decode_device in MPS child; only log prefill_device free memory!
    torch.accelerator.set_device_index(prefill_device)
    ext = load_extension()
    try:
        free_p, tot_p = torch.cuda.mem_get_info(prefill_device)
        logger.info(
            "UKV MPS child pid=%d prefill_dev=%d (free=%.2f/%.2fGB) "
            "decode_dev=%d mps_pipe=%s",
            os.getpid(),
            prefill_device,
            free_p / 1e9,
            tot_p / 1e9,
            decode_device,
            os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
        )
    except Exception:
        pass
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
    for name in (
        "writeback_descriptor_bytes",
        "writeback_entry_bytes",
        "writeback_max_entries",
    ):
        if int(getattr(ext, name)()) != int(payload[name]):
            raise RuntimeError(
                f"peer-fetch {name} disagrees between parent and child: "
                f"{payload[name]} vs {getattr(ext, name)()}."
            )
    if bool(payload.get("writeback_enabled", False)):
        for name in (
            "writeback_descriptor",
            "writeback_scratch",
            "writeback_descriptor_bytes_total",
            "writeback_scratch_bytes_total",
        ):
            if name not in payload:
                raise RuntimeError(f"writeback-enabled peer fetch is missing {name}")
    conserve_pool = bool(payload.get("conserve_pool", False))
    if use_tma and not ext.has_tma():
        raise RuntimeError(
            "TMA was requested but this extension was built without it; "
            "rebuild for sm_90 or run with the vector path."
        )

    # Regions are described as allocation handle + byte offset, so one opened
    # base can serve several regions carved out of it (and across slots sharing
    # one MPS child, e.g. the producer's packed KV pool).
    opened: dict[bytes, int] = shared_opened if shared_opened is not None else {}

    def resolve(region: dict[str, Any]) -> int:
        handle = region["handle"]
        base = opened.get(handle)
        if base is None:
            try:
                base = int(ext.open_region(handle, 0, prefill_device))
            except Exception as err:
                free_p, tot_p = (0, 0)
                try:
                    free_p, tot_p = torch.cuda.mem_get_info(prefill_device)
                except Exception:
                    pass
                logger.error(
                    "UKV MPS open_region failed: pid=%d prefill_dev=%d decode_dev=%d "
                    "free=%.2f/%.2fGB err=%s",
                    os.getpid(),
                    prefill_device,
                    decode_device,
                    free_p / 1e9,
                    tot_p / 1e9,
                    err,
                )
                raise
            opened[handle] = base
        return base + int(region["offset"])

    control_ptr = resolve(payload["control"])
    request_ptr = resolve(payload["request"])
    staging_ptr = resolve(payload["staging"])
    packed_ptr = resolve(payload["packed"])
    _maybe_start_engine_watchdog(ext, control_ptr)
    if bool(payload.get("writeback_enabled", False)):
        resolve(payload["writeback_descriptor"])
        resolve(payload["writeback_scratch"])
        if int(payload["writeback_descriptor_bytes_total"]) <= 0:
            raise RuntimeError("writeback descriptor region must be non-empty")
        if int(payload["writeback_scratch_bytes_total"]) <= 0:
            raise RuntimeError("writeback scratch region must be non-empty")

    # Pipelined copy modes are TMA-only; a non-sm90 pairing falls back to the
    # legacy synchronous loop rather than faulting at start. The decode side
    # publishes row masks exactly when this reports copy_mode 9, and stages
    # token-addressed exactly when it reports staging_addressing "token" (a
    # consumer that asked for it refuses anything else).
    copy_mode = int(payload.get("copy_mode", 0)) if use_tma else 0
    row_layout = payload.get("row_layout") if copy_mode == 9 else None
    token_rows = bool(payload.get("staging_token_rows")) and copy_mode == 9
    capabilities["copy_mode"] = copy_mode
    capabilities["row_layout"] = list(row_layout) if row_layout else None
    capabilities["staging_addressing"] = "token" if token_rows else "page"
    candidate_rows = use_candidate_rows(
        payload.get("row_engine"),
        copy_mode,
        row_layout,
        hasattr(ext, "candidate_rows_ctas"),
    )
    capabilities["row_engine"] = "candidate" if candidate_rows else "production"
    # Fetch bandwidth scales with the copy engine's CTAs, which it takes
    # from the producer GPU's SMs for as long as it is resident. The
    # candidate row engine is compiled for a fixed fetch CTA count.
    persistent_ctas = int(
        os.environ.get(
            "UNIFIED_KV_PERSISTENT_CTAS",
            ext.candidate_rows_ctas() if candidate_rows else ext.persistent_ctas(),
        )
    )
    row_engine = {}
    if row_layout:
        page_rows, value_bytes, scale_bytes = (int(v) for v in row_layout)
        row_engine = dict(
            row_page_rows=page_rows,
            row_value_bytes=value_bytes,
            row_scale_bytes=scale_bytes,
            staging_token_rows=token_rows,
        )
        if candidate_rows:
            row_engine["row_engine"] = 1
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
        copy_mode=copy_mode,
        persistent_ctas=persistent_ctas,
        conserve_pool=conserve_pool,
        writeback_descriptor_ptr=(
            int(resolve(payload["writeback_descriptor"]))
            if bool(payload.get("writeback_enabled", False))
            else 0
        ),
        writeback_descriptor_bytes=(
            int(payload.get("writeback_descriptor_bytes_total", 0))
        ),
        writeback_descriptor_slots=int(payload.get("writeback_descriptor_slots", 0)),
        writeback_entries_per_descriptor=int(
            payload.get("writeback_entries_per_desc", 0)
        ),
        writeback_scratch_ptr=(
            int(resolve(payload["writeback_scratch"]))
            if bool(payload.get("writeback_enabled", False))
            else 0
        ),
        writeback_scratch_bytes=int(payload.get("writeback_scratch_bytes_total", 0)),
        row_metadata_max_bytes=int(payload.get("row_metadata_max_bytes", 0)),
        swapped_block_ring_ptr=(
            int(resolve(payload["swapped_block_ring"]))
            if payload.get("swapped_block_ring") is not None
            else 0
        ),
        swapped_block_ring_capacity=int(payload.get("swapped_block_ring_capacity", 0)),
        **_writeback_timing_options(),
        **row_engine,
    )
    conn.send(
        {
            "type": "ready",
            "pid": os.getpid(),
            "use_tma": use_tma,
            "opened_allocations": len(opened),
            "persistent_ctas": persistent_ctas,
            "capabilities": capabilities,
            "launch": dict(_launch_info),
        }
    )
    return opened


def _maybe_start_nvls_stats_logger(ext, prefill_device: int) -> None:
    """Periodically emit prefill_nvls_stats (mc/mismatch/partial/total) to log.

    When ``UNIFIED_KV_NVLS_TRACE_DIR`` is set, also drains per-round
    ``UkvNvlsTraceRecord`` entries from the GPU ring buffer into a binary file
    plus periodic ``(host_wall_ns, gpu_globaltimer_ns)`` clock anchors.
    """
    import json
    import socket
    import threading

    trace_dir = os.environ.get("UNIFIED_KV_NVLS_TRACE_DIR", "").strip()
    trace_enabled = bool(trace_dir) and hasattr(ext, "prefill_nvls_trace_drain")

    def _poll() -> None:
        last_total = -1
        trace_fh = None
        clock_fh = None
        trace_cursor = 0
        total_lost = 0
        drain_tick = 0
        host_tag = os.environ.get("VLLM_HOST_IP", "").strip() or socket.gethostname()
        pid = os.getpid()

        if trace_enabled:
            try:
                os.makedirs(trace_dir, exist_ok=True)
                cap, rec_bytes, row_bytes, init_h_ns, init_g_ns = (
                    ext.prefill_nvls_trace_layout()
                )
                if cap > 0:
                    stem = f"nvls_{host_tag}_gpu{prefill_device}_pid{pid}"
                    trace_path = os.path.join(trace_dir, f"{stem}.bin")
                    clock_path = os.path.join(trace_dir, f"{stem}.clock.jsonl")
                    trace_fh = open(trace_path, "wb")
                    clock_fh = open(clock_path, "w", encoding="utf-8")
                    clock_fh.write(
                        json.dumps(
                            {
                                "kind": "meta",
                                "host": host_tag,
                                "prefill_device": prefill_device,
                                "pid": pid,
                                "capacity": int(cap),
                                "record_bytes": int(rec_bytes),
                                "row_bytes": int(row_bytes),
                                "init_host_ns": int(init_h_ns),
                                "init_gpu_ns": int(init_g_ns),
                                "trace_file": os.path.basename(trace_path),
                            }
                        )
                        + "\n"
                    )
                    clock_fh.flush()
                    logger.info(
                        "[ukv-nvls-trace] enabled on prefill_dev=%d cap=%d "
                        "rec_bytes=%d row_bytes=%d path=%s",
                        prefill_device,
                        cap,
                        rec_bytes,
                        row_bytes,
                        trace_path,
                    )
            except Exception:
                logger.exception(
                    "[ukv-nvls-trace] init failed on prefill_dev=%d", prefill_device
                )
                trace_fh = None
                clock_fh = None

        def _drain_once() -> None:
            nonlocal trace_cursor, total_lost
            if trace_fh is None or clock_fh is None:
                return
            try:
                new_cur, lost, raw = ext.prefill_nvls_trace_drain(trace_cursor)
                if raw:
                    trace_fh.write(raw)
                    trace_fh.flush()
                trace_cursor = int(new_cur)
                total_lost += int(lost)
                h_ns, g_ns, unc_ns = ext.prefill_nvls_clock_anchor()
                clock_fh.write(
                    json.dumps(
                        {
                            "kind": "anchor",
                            "host_ns": int(h_ns),
                            "gpu_ns": int(g_ns),
                            "uncertainty_ns": int(unc_ns),
                            "cursor": trace_cursor,
                            "lost": int(lost),
                            "total_lost": total_lost,
                        }
                    )
                    + "\n"
                )
                clock_fh.flush()
            except Exception:
                logger.exception(
                    "[ukv-nvls-trace] drain failed on prefill_dev=%d", prefill_device
                )

        try:
            while True:
                time.sleep(5.0)
                try:
                    if not ext.prefill_worker_running():
                        return
                    drain_tick += 1
                    if trace_fh is not None and (drain_tick % 3 == 0):
                        _drain_once()
                    if hasattr(ext, "prefill_nvls_stats_detail"):
                        d = ext.prefill_nvls_stats_detail()
                        mc, mm, partial, total = d[0], d[1], d[2], d[3]
                        if total != last_total and total > 0:
                            last_total = total
                            hit = 100.0 * mc / total
                            t_info = ""
                            if len(d) >= 19 and mc > 0:
                                g_us = d[14] / 1000.0 / mc
                                s_us = d[15] / 1000.0 / mc
                                c_us = d[16] / 1000.0 / mc
                                cp_us = d[17] / 1000.0 / mc
                                pg_avg = d[18] / float(mc)
                                t_info = (
                                    f" mc_avg_us=(gather={g_us:.1f} snap={s_us:.1f} "
                                    f"cmp={c_us:.1f} copy={cp_us:.1f} "
                                    f"tot={g_us+s_us+c_us+cp_us:.1f} pages={pg_avg:.1f})"
                                )
                            logger.info(
                                "[ukv-nvls-stats] prefill_dev=%d mc=%d mismatch=%d "
                                "partial=%d total=%d mc_hit=%.2f%% "
                                "mm_detail=(layer=%d rc=%d sb=%d off=%d rid=%d "
                                "page=%d mask=%d srow=%d diff_entries=%d tot_entries=%d)%s",
                                prefill_device,
                                mc,
                                mm,
                                partial,
                                total,
                                hit,
                                d[4],
                                d[5],
                                d[6],
                                d[7],
                                d[8],
                                d[9],
                                d[10],
                                d[11],
                                d[12],
                                d[13],
                                t_info,
                            )
                    else:
                        mc, mm, partial, total = ext.prefill_nvls_stats()
                        if total != last_total and total > 0:
                            last_total = total
                            hit = 100.0 * mc / total
                            logger.info(
                                "[ukv-nvls-stats] prefill_dev=%d mc=%d mismatch=%d "
                                "partial=%d total=%d mc_hit=%.2f%%",
                                prefill_device,
                                mc,
                                mm,
                                partial,
                                total,
                                hit,
                            )
                except Exception:
                    return
        finally:
            if trace_fh is not None:
                try:
                    _drain_once()
                    trace_fh.close()
                except Exception:
                    pass
            if clock_fh is not None:
                try:
                    clock_fh.close()
                except Exception:
                    pass

    threading.Thread(
        target=_poll,
        name=f"ukv-nvls-stats-gpu{prefill_device}",
        daemon=True,
    ).start()


def _run_init_nvls(
    conn: Connection,
    payload: dict[str, Any],
    mc_fd: int,
    staging_phys_fds: list[int],
    shared_opened: dict[bytes, int] | None = None,
) -> dict[bytes, int]:
    """Open K consumer regions, import MC FD, bind producer, start NVLS worker."""
    global _launch_info
    abi = int(payload.get("abi_version", -1))
    if abi != UKV_PEER_FETCH_ABI_VERSION:
        raise RuntimeError(
            f"Unified KV peer fetch ABI mismatch: parent {abi}, child "
            f"{UKV_PEER_FETCH_ABI_VERSION}."
        )
    prefill_device = int(payload["prefill_device"])
    consumers = list(payload["consumers"])
    if not consumers:
        raise RuntimeError("NVLS init payload has no consumers")
    use_tma = bool(payload.get("use_tma", False))
    # Gate MPS + SM90 against the first Decode device; remaining peers are
    # opened below and fail closed on missing peer access inside the ext.
    capabilities = check_prefill_capabilities(
        prefill_device, int(consumers[0]["decode_device"]), require_tma=use_tma
    )
    torch.accelerator.set_device_index(prefill_device)
    ext = load_extension()
    if not hasattr(ext, "prefill_start_nvls_worker"):
        raise RuntimeError(
            "unified_kv_peer_fetch lacks prefill_start_nvls_worker; rebuild the "
            "extension from this tree"
        )
    for name in (
        "control_bytes",
        "request_bytes",
        "writeback_descriptor_bytes",
        "writeback_entry_bytes",
        "writeback_max_entries",
    ):
        if int(getattr(ext, name)()) != int(payload[name]):
            raise RuntimeError(
                f"peer-fetch {name} disagrees between parent and child: "
                f"{payload[name]} vs {getattr(ext, name)()}"
            )
    opened: dict[bytes, int] = shared_opened if shared_opened is not None else {}

    def resolve(region: dict[str, Any]) -> int:
        handle = region["handle"]
        base = opened.get(handle)
        if base is None:
            base = int(ext.open_region(handle, 0, prefill_device))
            opened[handle] = base
        return base + int(region["offset"])

    decode_devices: list[int] = []
    control_ptrs: list[int] = []
    request_ptrs: list[int] = []
    unicast_staging_ptrs: list[int] = []
    staging_bytes = int(consumers[0]["staging_bytes"])
    mc_alloc_bytes = int(payload["mc_alloc_bytes"])
    if len(staging_phys_fds) != len(consumers):
        raise RuntimeError(
            f"NVLS phys_fd count {len(staging_phys_fds)} != consumers {len(consumers)}"
        )
    for consumer, phys_fd in zip(consumers, staging_phys_fds):
        decode_devices.append(int(consumer["decode_device"]))
        control_ptrs.append(resolve(consumer["control"]))
        request_ptrs.append(resolve(consumer["request"]))
        if consumer.get("staging") is not None:
            unicast_staging_ptrs.append(resolve(consumer["staging"]))
        else:
            va = int(
                ext.vmm_import_peer_staging(
                    int(phys_fd), mc_alloc_bytes, prefill_device
                )
            )
            unicast_staging_ptrs.append(va)
        try:
            os.close(int(phys_fd))
        except OSError:
            pass
        if int(consumer["staging_bytes"]) != staging_bytes:
            raise RuntimeError("NVLS consumers disagree on staging_bytes")
    packed_ptr = resolve(payload["packed"])
    _maybe_start_engine_watchdog(ext, control_ptrs[0])

    # Parent already AddDevice'd this Prefill GPU; child only needs the handle.
    mc_obj_id = int(
        ext.nvls_import_multicast(mc_fd, mc_alloc_bytes, prefill_device, False)
    )
    try:
        os.close(int(mc_fd))
    except OSError:
        pass
    mc_staging_ptr = int(ext.nvls_bind_producer_and_map(mc_obj_id, prefill_device))

    copy_mode = int(payload.get("copy_mode", 0)) if use_tma else 0
    row_layout = payload.get("row_layout") if copy_mode == 9 else None
    token_rows = bool(payload.get("staging_token_rows")) and copy_mode == 9
    capabilities["copy_mode"] = copy_mode
    capabilities["row_layout"] = list(row_layout) if row_layout else None
    capabilities["staging_addressing"] = "token" if token_rows else "page"
    capabilities["nvls"] = True
    capabilities["row_engine"] = "production"
    persistent_ctas = int(payload.get("persistent_ctas", 3))
    row_engine: dict[str, Any] = {}
    if row_layout:
        page_rows, value_bytes, scale_bytes = (int(v) for v in row_layout)
        row_engine = dict(
            row_page_rows=page_rows,
            row_value_bytes=value_bytes,
            row_scale_bytes=scale_bytes,
            staging_token_rows=token_rows,
        )
    _launch_info = {
        "nvls": True,
        "conserve_pool": bool(payload.get("conserve_pool", False)),
        "num_consumers": len(consumers),
        "mc_alloc_bytes": mc_alloc_bytes,
        "gather_grace_us": int(payload.get("gather_grace_us", 200)),
    }
    wb_owner_consumer = int(
        payload.get("wb_owner_consumer", prefill_device % max(1, len(consumers)))
    )
    wb_kwargs: dict[str, Any] = {}
    if hasattr(ext, "prefill_nvls_wb_push_ring_ptr"):
        wb_kwargs["wb_owner_consumer"] = wb_owner_consumer
        if bool(payload.get("enable_wb_push_ring", False)):
            wb_kwargs["enable_wb_push_ring"] = True
        if payload.get("swapped_block_ring") is not None:
            wb_kwargs["swapped_block_ring_ptr"] = resolve(
                payload["swapped_block_ring"]
            )
            wb_kwargs["swapped_block_ring_capacity"] = int(
                payload.get("swapped_block_ring_capacity", 0)
            )
    ext.prefill_start_nvls_worker(
        prefill_device=prefill_device,
        decode_devices=decode_devices,
        control_ptrs=control_ptrs,
        request_ptrs=request_ptrs,
        unicast_staging_ptrs=unicast_staging_ptrs,
        mc_staging_ptr=mc_staging_ptr,
        staging_bytes=staging_bytes,
        packed_ptr=packed_ptr,
        packed_bytes=int(payload["packed_bytes"]),
        layer_offsets=[int(v) for v in payload["layer_offsets"]],
        frame_stride_bytes=int(payload["frame_stride_bytes"]),
        payload_bytes=int(payload["payload_bytes"]),
        destination_slot_bytes=int(payload["destination_slot_bytes"]),
        max_requests=int(payload["max_requests"]),
        max_pages_per_request=int(payload["max_pages_per_request"]),
        persistent_ctas=persistent_ctas,
        conserve_pool=bool(payload.get("conserve_pool", False)),
        row_metadata_max_bytes=int(payload.get("row_metadata_max_bytes", 0)),
        gather_grace_us=int(payload.get("gather_grace_us", 200)),
        **row_engine,
        **wb_kwargs,
    )
    if hasattr(ext, "prefill_nvls_push_ring_ptr"):
        push_ring_ptr = int(ext.prefill_nvls_push_ring_ptr())
        if push_ring_ptr != 0:
            import base64

            pr_handle, pr_offset, pr_bytes = ext.export_region(push_ring_ptr)
            capabilities["push_ring"] = {
                "handle_b64": base64.b64encode(bytes(pr_handle)).decode("ascii"),
                "offset": int(pr_offset),
                "bytes": int(pr_bytes),
            }
    if hasattr(ext, "prefill_nvls_wb_push_ring_ptr"):
        wb_ring_ptr = int(ext.prefill_nvls_wb_push_ring_ptr())
        if wb_ring_ptr != 0:
            import base64

            wb_handle, wb_offset, wb_bytes = ext.export_region(wb_ring_ptr)
            capabilities["wb_push_ring"] = {
                "handle_b64": base64.b64encode(bytes(wb_handle)).decode("ascii"),
                "offset": int(wb_offset),
                "bytes": int(wb_bytes),
                "owner_tp": int(wb_owner_consumer),
            }
    _maybe_start_nvls_stats_logger(ext, prefill_device)
    conn.send(
        {
            "type": "ready",
            "pid": os.getpid(),
            "use_tma": use_tma,
            "opened_allocations": len(opened),
            "persistent_ctas": persistent_ctas,
            "capabilities": capabilities,
            "launch": dict(_launch_info),
            "nvls": True,
        }
    )
    return opened


def _install_request(ext, msg: dict[str, Any]) -> int:
    # Conservation installs one row per peer-fetch layer; the legacy path
    # carries a single representative row.
    by_layer = msg.get("block_rows_by_layer")
    if by_layer is not None:
        rows = torch.tensor(by_layer, dtype=torch.int32, device="cpu")
    else:
        rows = torch.tensor(msg["block_rows"], dtype=torch.int32, device="cpu")
    return int(
        ext.prefill_install_request(
            int(msg["prefill_request_id"]),
            rows,
            int(msg.get("request_generation", 0)),
        )
    )


def _mark_pages_decode(ext, msg: dict[str, Any]) -> int:
    pages = torch.tensor(msg["logical_page_ids"], dtype=torch.int32, device="cpu")
    return int(
        ext.prefill_mark_pages_decode(
            int(msg["prefill_request_id"]),
            pages,
            int(msg.get("layer_index", -1)),
        )
    )


def _mark_layers_decode(ext, msg: dict[str, Any]) -> int:
    layers = msg["layer_indices"]
    offsets = msg["page_offsets"]
    pages = msg["logical_page_ids"]
    request_id = int(msg["prefill_request_id"])
    if not hasattr(ext, "prefill_mark_pages_decode_layers"):
        return sum(
            int(
                ext.prefill_mark_pages_decode(
                    request_id,
                    torch.tensor(
                        pages[offsets[i] : offsets[i + 1]],
                        dtype=torch.int32,
                        device="cpu",
                    ),
                    int(layer),
                )
            )
            for i, layer in enumerate(layers)
            if offsets[i + 1] > offsets[i]
        )
    return int(
        ext.prefill_mark_pages_decode_layers(
            request_id,
            torch.tensor(layers, dtype=torch.int32, device="cpu"),
            torch.tensor(offsets, dtype=torch.int32, device="cpu"),
            torch.tensor(pages, dtype=torch.int32, device="cpu"),
        )
    )


def _maybe_start_engine_watchdog(ext, control_ptr: int) -> None:
    """Debug watchdog (UNIFIED_KV_PF_WATCHDOG=1): record engine state.

    Polls the shared control block and the host-side engine flag directly
    from this process (no pipe traffic, so it cannot interleave with
    command responses) and appends JSON lines to
    ``/tmp/ukv_pf_watchdog_producer_<pid>.jsonl``. The post-mortem state —
    ``request_ready`` stuck at 1 and ``completion_seq`` frozen while
    ``running`` stays true — distinguishes a wedged engine CTA from a
    trapped kernel or a dead process; errors surfacing on later CUDA calls
    identify a trapped context.
    """
    import json
    import os
    import threading
    import time

    if os.environ.get("UNIFIED_KV_PF_WATCHDOG", "0") != "1":
        return
    path = f"/tmp/ukv_pf_watchdog_producer_{os.getpid()}.jsonl"
    out = open(path, "a", buffering=1)

    def _poll() -> None:
        last: tuple | None = None
        heartbeat = 0.0
        while True:
            try:
                running = bool(ext.prefill_worker_running())
                state = ext.read_control(int(control_ptr))
                record = (
                    running,
                    int(state[0]),
                    int(state[1]),
                    int(state[2]),
                    int(state[3]),
                )
                now = time.time()
                if record != last or now - heartbeat >= 5.0:
                    heartbeat = now
                    out.write(
                        json.dumps(
                            {
                                "t": round(now, 3),
                                "running": running,
                                "request_ready": record[1],
                                "completion_seq": record[2],
                                "fault_code": record[3],
                                "fault_detail": record[4],
                            }
                        )
                        + "\n"
                    )
                    last = record
            except Exception as exc:
                out.write(
                    json.dumps({"t": round(time.time(), 3), "error": repr(exc)}) + "\n"
                )
            time.sleep(0.25)

    threading.Thread(target=_poll, name="ukv-pf-engine-watchdog", daemon=True).start()


_INSTALL_RECORD_FIELDS = (
    "prefill_device",
    "decode_device",
    "copy_mode",
    "row_engine",
    "row_layout",
    "staging_token_rows",
    "conserve_pool",
    "staging_bytes",
    "packed_bytes",
    "layer_offsets",
    "frame_stride_bytes",
    "payload_bytes",
    "destination_slot_bytes",
    "max_requests",
    "max_pages_per_request",
    "row_metadata_max_bytes",
)


def _open_install_record(payload: dict[str, Any]):
    """Debug only (UNIFIED_KV_PF_INSTALL_RECORD_DIR): the engine's pool geometry
    and every request-table update, one JSON line each, for offline replay."""
    record_dir = os.environ.get("UNIFIED_KV_PF_INSTALL_RECORD_DIR")
    if not record_dir:
        return None
    os.makedirs(record_dir, exist_ok=True)
    path = os.path.join(record_dir, f"p{int(payload['prefill_device'])}.jsonl")
    out = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
    geometry = {name: payload.get(name) for name in _INSTALL_RECORD_FIELDS}
    out.write(json.dumps({"t": time.time(), "cmd": "init", **geometry}) + "\n")
    return out


def run_mps_worker_main(conn: Connection) -> None:
    """Run the blocking MPS worker command loop.

    Supports both legacy single-slot mode and multi-slot multiplexed mode
    (messages carry ``slot`` in [0, 8), allowing one MPS child process on a
    producer GPU to serve all 4 consumer TP ranks under a single CUDA context).
    """
    ext = None
    opened_by_slot: dict[int, dict[bytes, int]] = {}
    opened_global: dict[bytes, int] = {}
    install_records: dict[int, Any] = {}
    try:
        ext = load_extension()
        timing_enabled = bool(os.environ.get("UNIFIED_KV_WRITEBACK_TIMING_DIR"))
        next_timing_export = time.monotonic() + 2.0 if timing_enabled else 0.0

        while True:
            if timing_enabled:
                if time.monotonic() >= next_timing_export:
                    _dump_writeback_timing(ext)
                    next_timing_export = time.monotonic() + 2.0
                if not conn.poll(1.0):
                    continue
            msg = conn.recv()
            cmd = msg.get("cmd")
            slot = int(msg.get("slot", 0))
            if hasattr(ext, "prefill_set_worker_slot"):
                ext.prefill_set_worker_slot(slot)
            if cmd == "init":
                opened_by_slot[slot] = _run_init(
                    conn, msg["payload"], shared_opened=opened_global
                )
                install_records[slot] = _open_install_record(msg["payload"])
                continue
            if cmd == "init_nvls":
                from multiprocessing.reduction import recv_handle

                mc_fd = int(recv_handle(conn))
                n_consumers = len(msg["payload"]["consumers"])
                staging_phys_fds = [int(recv_handle(conn)) for _ in range(n_consumers)]
                opened_by_slot[slot] = _run_init_nvls(
                    conn,
                    msg["payload"],
                    mc_fd,
                    staging_phys_fds,
                    shared_opened=opened_global,
                )
                install_records[slot] = _open_install_record(msg["payload"])
                continue
            install_record = install_records.get(slot)
            if install_record is not None and cmd in (
                "install_request",
                "remove_request",
                "mark_pages_decode",
                "mark_layers_decode",
            ):
                install_record.write(json.dumps({"t": time.time(), **msg}) + "\n")
            if cmd == "install_request":
                evicted = _install_request(ext, msg)
                conn.send({"type": "ack", "cmd": cmd, "evicted": evicted})
            elif cmd == "remove_request":
                removed = bool(
                    ext.prefill_remove_request(int(msg["prefill_request_id"]))
                )
                conn.send({"type": "ack", "cmd": cmd, "removed": removed})
            elif cmd == "mark_pages_decode":
                marked = _mark_pages_decode(ext, msg)
                conn.send({"type": "ack", "cmd": cmd, "marked": marked})
            elif cmd == "mark_layers_decode":
                marked = _mark_layers_decode(ext, msg)
                conn.send({"type": "ack", "cmd": cmd, "marked": marked})
            elif cmd == "request_rows":
                rows = ext.prefill_request_rows(int(msg["prefill_request_id"]))
                conn.send({"type": "ack", "cmd": cmd, "rows": rows.numpy()})
            elif cmd == "health":
                conn.send(
                    {
                        "type": "health",
                        "ok": bool(ext.prefill_worker_running()),
                        "installed": int(ext.prefill_installed_count()),
                        "launch": dict(_launch_info),
                        "row_stats": [int(v) for v in ext.row_metadata_stats()],
                    }
                )
            elif cmd == "read_control":
                conn.send(
                    {
                        "type": "control",
                        "state": list(ext.read_control(int(msg["control_ptr"]))),
                    }
                )
            elif cmd == "shutdown_slot":
                if ext.prefill_worker_running():
                    ext.prefill_stop_worker()
                opened_by_slot.pop(slot, None)
                conn.send({"type": "ack", "cmd": cmd})
                if not opened_by_slot:
                    for base in opened_global.values():
                        ext.close_region(base)
                    opened_global.clear()
                    return
            elif cmd == "shutdown":
                for s in list(opened_by_slot.keys()):
                    if hasattr(ext, "prefill_set_worker_slot"):
                        ext.prefill_set_worker_slot(s)
                    if ext.prefill_worker_running():
                        ext.prefill_stop_worker()
                opened_by_slot.clear()
                for base in opened_global.values():
                    ext.close_region(base)
                opened_global.clear()
                _dump_writeback_timing(ext)
                conn.send({"type": "ack", "cmd": cmd})
                return
            else:
                raise RuntimeError(f"unknown peer fetch worker command: {cmd!r}")
    except BaseException as error:
        with contextlib.suppress(Exception):
            conn.send(
                {
                    "type": "error",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
        if ext is not None:
            for s in list(opened_by_slot.keys()) or [0]:
                with contextlib.suppress(Exception):
                    if hasattr(ext, "prefill_set_worker_slot"):
                        ext.prefill_set_worker_slot(s)
                    if ext.prefill_worker_running():
                        ext.prefill_stop_worker()
                        _dump_writeback_timing(ext)
            for base in opened_global.values():
                with contextlib.suppress(Exception):
                    ext.close_region(base)
        raise
