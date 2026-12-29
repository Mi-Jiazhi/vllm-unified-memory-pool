# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone test: Persistent Kernel bidirectional IPC exchange.

Validates that two processes (simulating prefill & decode on the same node)
can exchange CUDA IPC handles for their respective buffers and perform
cross-process read/write.

Key insight: cudaIpcGetMemHandle returns a handle for the ALLOCATION BASE,
not the tensor's data_ptr. So we allocate ONE contiguous buffer per side
and communicate offsets within it.

Prefill allocates: [signal_in | request_buffer] as one allocation
Decode allocates: [staging_buffer | completion_signal] as one allocation

Run: python tests/lserve/test_pk_ipc_exchange.py

Requirements: 2 GPUs on same node (NVLink or PCIe P2P capable).
"""

import ctypes
import multiprocessing as mp
import sys

import torch

# Constants
PK_MAX_MISS_PAGES = 64  # smaller for test
PK_REQUEST_BUFFER_SLOTS = PK_MAX_MISS_PAGES + 16
PK_SIGNAL_SLOTS = 8
PAGE_SIZE_BYTES = 4096  # small page for test

# Compute sizes in bytes
SIGNAL_IN_BYTES = PK_SIGNAL_SLOTS * 4  # int32
REQUEST_BUFFER_BYTES = PK_REQUEST_BUFFER_SLOTS * 4  # int32
STAGING_BYTES = PK_MAX_MISS_PAGES * PAGE_SIZE_BYTES  # int8
COMPLETION_SIGNAL_BYTES = PK_SIGNAL_SLOTS * 4  # int32

# Total allocation sizes (aligned to 256 bytes for safety)
PREFILL_ALLOC_BYTES = ((SIGNAL_IN_BYTES + 255) // 256) * 256 + REQUEST_BUFFER_BYTES
DECODE_ALLOC_BYTES = ((STAGING_BYTES + 255) // 256) * 256 + COMPLETION_SIGNAL_BYTES

# Offsets within allocations
SIGNAL_IN_OFFSET = 0
REQUEST_BUFFER_OFFSET = ((SIGNAL_IN_BYTES + 255) // 256) * 256
STAGING_OFFSET = 0
COMPLETION_SIGNAL_OFFSET = ((STAGING_BYTES + 255) // 256) * 256


def prefill_process(
    prefill_to_decode: mp.Queue,
    decode_to_prefill: mp.Queue,
    result_queue: mp.Queue,
    device: int,
):
    """Prefill side: allocate single buffer, export handle, exchange, validate."""
    try:
        torch.cuda.set_device(device)
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()

        # --- Allocate ONE contiguous buffer (cudaMalloc to avoid caching allocator) ---
        alloc_size = PREFILL_ALLOC_BYTES
        alloc_ptr = lib.cudaMalloc(alloc_size)
        base_ptr = alloc_ptr.value
        print(
            f"[Prefill] cudaMalloc {alloc_size} bytes on cuda:{device}, "
            f"ptr=0x{base_ptr:x}"
        )

        # Create tensor views via offsets
        signal_in_ptr = base_ptr + SIGNAL_IN_OFFSET
        request_buffer_ptr = base_ptr + REQUEST_BUFFER_OFFSET

        # Zero-initialize
        cuda_rt = ctypes.CDLL("libcudart.so")
        cuda_memset = cuda_rt.cudaMemset
        cuda_memset.restype = ctypes.c_int
        cuda_memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        cuda_memset(ctypes.c_void_p(base_ptr), 0, ctypes.c_size_t(alloc_size))
        torch.cuda.synchronize()

        # Export IPC handle for the allocation
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
        handle_bytes = bytes(handle)

        # Send to decode
        prefill_to_decode.put(
            {
                "handle": handle_bytes,
                "signal_in_offset": SIGNAL_IN_OFFSET,
                "request_buffer_offset": REQUEST_BUFFER_OFFSET,
                "signal_in_bytes": SIGNAL_IN_BYTES,
                "request_buffer_bytes": REQUEST_BUFFER_BYTES,
                "alloc_size": alloc_size,
            }
        )
        print(
            f"[Prefill] Sent IPC handle + offsets to decode "
            f"(signal@{SIGNAL_IN_OFFSET}, request@{REQUEST_BUFFER_OFFSET})"
        )

        # --- Receive decode's handle ---
        decode_payload = decode_to_prefill.get(timeout=30)
        decode_handle = cudaIpcMemHandle_t.from_buffer_copy(decode_payload["handle"])
        decode_base = lib.cudaIpcOpenMemHandle(decode_handle)
        decode_base_ptr = decode_base.value

        remote_staging_ptr = decode_base_ptr + decode_payload["staging_offset"]
        remote_completion_ptr = (
            decode_base_ptr + decode_payload["completion_signal_offset"]
        )
        print(
            f"[Prefill] Opened decode's handle: base=0x{decode_base_ptr:x}, "
            f"staging@0x{remote_staging_ptr:x}, "
            f"completion@0x{remote_completion_ptr:x}"
        )

        # --- Validate: write to decode's staging via IPC ---
        cuda_memcpy = cuda_rt.cudaMemcpy
        cuda_memcpy.restype = ctypes.c_int
        cuda_memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]

        pattern = torch.arange(64, dtype=torch.uint8, device=f"cuda:{device}")
        ret = cuda_memcpy(
            ctypes.c_void_p(remote_staging_ptr),
            ctypes.c_void_p(pattern.data_ptr()),
            ctypes.c_size_t(64),
            ctypes.c_int(3),  # D2D
        )
        assert ret == 0, f"cudaMemcpy to staging failed: {ret}"

        # Write completion signal: [0xBEEF, 64, 0, 0, ...]
        comp_data = torch.tensor(
            [0xBEEF, 64, 0, 0, 0, 0, 0, 0],
            dtype=torch.int32,
            device=f"cuda:{device}",
        )
        ret = cuda_memcpy(
            ctypes.c_void_p(remote_completion_ptr),
            ctypes.c_void_p(comp_data.data_ptr()),
            ctypes.c_size_t(PK_SIGNAL_SLOTS * 4),
            ctypes.c_int(3),
        )
        assert ret == 0, f"cudaMemcpy to completion failed: {ret}"
        torch.cuda.synchronize()
        print("[Prefill] Wrote pattern to decode's staging + completion via IPC")

        # Signal decode
        prefill_to_decode.put("prefill_writes_done")

        # --- Wait for decode to write to our buffers ---
        msg = decode_to_prefill.get(timeout=30)
        assert msg == "decode_writes_done", f"Unexpected: {msg}"
        torch.cuda.synchronize()

        # Read local signal_in
        local_signal = torch.zeros(
            PK_SIGNAL_SLOTS, dtype=torch.int32, device=f"cuda:{device}"
        )
        ret = cuda_memcpy(
            ctypes.c_void_p(local_signal.data_ptr()),
            ctypes.c_void_p(signal_in_ptr),
            ctypes.c_size_t(SIGNAL_IN_BYTES),
            ctypes.c_int(3),
        )
        torch.cuda.synchronize()
        signal_vals = local_signal.cpu().tolist()
        print(f"[Prefill] Local signal_in: {signal_vals}")

        if signal_vals[0] == 0xDEAD and signal_vals[1] == 42:
            print("[Prefill] ✓ signal_in validation PASSED")
        else:
            print("[Prefill] ✗ signal_in validation FAILED")
            result_queue.put("FAIL_SIGNAL_IN")
            return

        # Read local request_buffer
        local_req = torch.zeros(16, dtype=torch.int32, device=f"cuda:{device}")
        ret = cuda_memcpy(
            ctypes.c_void_p(local_req.data_ptr()),
            ctypes.c_void_p(request_buffer_ptr),
            ctypes.c_size_t(16 * 4),
            ctypes.c_int(3),
        )
        torch.cuda.synchronize()
        req_vals = local_req.cpu().tolist()
        print(f"[Prefill] Local request_buffer[0:16]: {req_vals}")

        expected_pages = list(range(10, 26))
        if req_vals == expected_pages:
            print("[Prefill] ✓ request_buffer validation PASSED")
        else:
            print("[Prefill] ✗ request_buffer validation FAILED")
            result_queue.put("FAIL_REQUEST_BUFFER")
            return

        result_queue.put("PREFILL_PASS")

    except Exception as e:
        import traceback

        traceback.print_exc()
        result_queue.put(f"PREFILL_ERROR: {e}")


def decode_process(
    prefill_to_decode: mp.Queue,
    decode_to_prefill: mp.Queue,
    result_queue: mp.Queue,
    device: int,
):
    """Decode side: allocate single buffer, export handle, exchange, validate."""
    try:
        torch.cuda.set_device(device)
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()

        # --- Allocate ONE contiguous buffer ---
        alloc_size = DECODE_ALLOC_BYTES
        alloc_ptr = lib.cudaMalloc(alloc_size)
        base_ptr = alloc_ptr.value
        print(
            f"[Decode] cudaMalloc {alloc_size} bytes on cuda:{device}, "
            f"ptr=0x{base_ptr:x}"
        )

        staging_ptr = base_ptr + STAGING_OFFSET
        completion_ptr = base_ptr + COMPLETION_SIGNAL_OFFSET

        # Zero-initialize
        cuda_rt = ctypes.CDLL("libcudart.so")
        cuda_memset = cuda_rt.cudaMemset
        cuda_memset.restype = ctypes.c_int
        cuda_memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        cuda_memset(ctypes.c_void_p(base_ptr), 0, ctypes.c_size_t(alloc_size))
        torch.cuda.synchronize()

        # Export IPC handle
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
        handle_bytes = bytes(handle)

        # Send to prefill
        decode_to_prefill.put(
            {
                "handle": handle_bytes,
                "staging_offset": STAGING_OFFSET,
                "completion_signal_offset": COMPLETION_SIGNAL_OFFSET,
                "staging_bytes": STAGING_BYTES,
                "completion_signal_bytes": COMPLETION_SIGNAL_BYTES,
                "alloc_size": alloc_size,
            }
        )
        print(
            f"[Decode] Sent IPC handle + offsets to prefill "
            f"(staging@{STAGING_OFFSET}, completion@{COMPLETION_SIGNAL_OFFSET})"
        )

        # --- Receive prefill's handle ---
        prefill_payload = prefill_to_decode.get(timeout=30)
        prefill_handle = cudaIpcMemHandle_t.from_buffer_copy(prefill_payload["handle"])
        prefill_base = lib.cudaIpcOpenMemHandle(prefill_handle)
        prefill_base_ptr = prefill_base.value

        remote_signal_in_ptr = prefill_base_ptr + prefill_payload["signal_in_offset"]
        remote_request_buffer_ptr = (
            prefill_base_ptr + prefill_payload["request_buffer_offset"]
        )
        print(
            f"[Decode] Opened prefill's handle: base=0x{prefill_base_ptr:x}, "
            f"signal_in@0x{remote_signal_in_ptr:x}, "
            f"request_buf@0x{remote_request_buffer_ptr:x}"
        )

        # --- Validate: write to prefill's buffers via IPC ---
        cuda_memcpy = cuda_rt.cudaMemcpy
        cuda_memcpy.restype = ctypes.c_int
        cuda_memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]

        # Write signal: [0xDEAD, 42, ...]
        signal_data = torch.tensor(
            [0xDEAD, 42, 0, 0, 0, 0, 0, 0],
            dtype=torch.int32,
            device=f"cuda:{device}",
        )
        ret = cuda_memcpy(
            ctypes.c_void_p(remote_signal_in_ptr),
            ctypes.c_void_p(signal_data.data_ptr()),
            ctypes.c_size_t(PK_SIGNAL_SLOTS * 4),
            ctypes.c_int(3),
        )
        assert ret == 0, f"cudaMemcpy to signal_in failed: {ret}"

        # Write page IDs [10..25] to request_buffer
        page_ids = torch.arange(10, 26, dtype=torch.int32, device=f"cuda:{device}")
        ret = cuda_memcpy(
            ctypes.c_void_p(remote_request_buffer_ptr),
            ctypes.c_void_p(page_ids.data_ptr()),
            ctypes.c_size_t(16 * 4),
            ctypes.c_int(3),
        )
        assert ret == 0, f"cudaMemcpy to request_buffer failed: {ret}"
        torch.cuda.synchronize()
        print("[Decode] Wrote signal + page IDs to prefill's buffers via IPC")

        # Signal prefill
        decode_to_prefill.put("decode_writes_done")

        # --- Wait for prefill to write to our staging + completion ---
        msg = prefill_to_decode.get(timeout=30)
        assert msg == "prefill_writes_done", f"Unexpected: {msg}"
        torch.cuda.synchronize()

        # Read local staging
        local_staging = torch.zeros(64, dtype=torch.uint8, device=f"cuda:{device}")
        ret = cuda_memcpy(
            ctypes.c_void_p(local_staging.data_ptr()),
            ctypes.c_void_p(staging_ptr),
            ctypes.c_size_t(64),
            ctypes.c_int(3),
        )
        torch.cuda.synchronize()
        staging_vals = local_staging.cpu().tolist()
        print(f"[Decode] Local staging[0:16]: {staging_vals[:16]}")

        expected = list(range(64))
        if staging_vals == expected:
            print("[Decode] ✓ staging_buffer validation PASSED")
        else:
            print("[Decode] ✗ staging_buffer validation FAILED")
            result_queue.put("FAIL_STAGING")
            return

        # Read local completion signal
        local_comp = torch.zeros(
            PK_SIGNAL_SLOTS, dtype=torch.int32, device=f"cuda:{device}"
        )
        ret = cuda_memcpy(
            ctypes.c_void_p(local_comp.data_ptr()),
            ctypes.c_void_p(completion_ptr),
            ctypes.c_size_t(COMPLETION_SIGNAL_BYTES),
            ctypes.c_int(3),
        )
        torch.cuda.synchronize()
        comp_vals = local_comp.cpu().tolist()
        print(f"[Decode] Local completion_signal: {comp_vals}")

        if comp_vals[0] == 0xBEEF and comp_vals[1] == 64:
            print("[Decode] ✓ completion_signal validation PASSED")
        else:
            print("[Decode] ✗ completion_signal validation FAILED")
            result_queue.put("FAIL_COMPLETION")
            return

        result_queue.put("DECODE_PASS")

    except Exception as e:
        import traceback

        traceback.print_exc()
        result_queue.put(f"DECODE_ERROR: {e}")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return 1

    num_gpus = torch.cuda.device_count()
    if num_gpus < 2:
        print(f"Need 2 GPUs, found {num_gpus}")
        return 1

    can_access = torch.cuda.can_device_access_peer(0, 1)
    print(f"GPU 0 → GPU 1 peer access: {can_access}")

    print(f"\n{'=' * 60}")
    print("Persistent Kernel Bidirectional IPC Exchange Test")
    print(f"{'=' * 60}")
    print(f"GPU 0 (prefill): {torch.cuda.get_device_name(0)}")
    print(f"GPU 1 (decode):  {torch.cuda.get_device_name(1)}")
    print(
        f"Prefill alloc: {PREFILL_ALLOC_BYTES} bytes "
        f"(signal_in@{SIGNAL_IN_OFFSET} + request_buf@{REQUEST_BUFFER_OFFSET})"
    )
    print(
        f"Decode alloc:  {DECODE_ALLOC_BYTES} bytes "
        f"(staging@{STAGING_OFFSET} + completion@{COMPLETION_SIGNAL_OFFSET})"
    )
    print()

    prefill_to_decode = mp.Queue()
    decode_to_prefill = mp.Queue()
    result_queue = mp.Queue()

    prefill = mp.Process(
        target=prefill_process,
        args=(prefill_to_decode, decode_to_prefill, result_queue, 0),
    )
    decode = mp.Process(
        target=decode_process,
        args=(prefill_to_decode, decode_to_prefill, result_queue, 1),
    )

    prefill.start()
    decode.start()

    prefill.join(timeout=60)
    decode.join(timeout=60)

    results = []
    while not result_queue.empty():
        results.append(result_queue.get_nowait())

    print(f"\n{'=' * 60}")
    print(f"Results: {results}")
    if "PREFILL_PASS" in results and "DECODE_PASS" in results:
        print("ALL TESTS PASSED ✓")
        print()
        print("Validated bidirectional IPC:")
        print("  • Prefill → Decode: staging_buffer write via IPC + local read")
        print("  • Prefill → Decode: completion_signal write via IPC + local read")
        print("  • Decode → Prefill: signal_in write via IPC + local read")
        print("  • Decode → Prefill: request_buffer write via IPC + local read")
        print()
        print("Ready for persistent kernel integration!")
        return 0
    else:
        print(f"FAILED: {results}")
        return 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
