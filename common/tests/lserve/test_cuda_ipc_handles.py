# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone CUDA IPC validation test.

Validates that two processes on the same node can share GPU memory via
CUDA IPC handles. This is the foundation for the persistent-kernel TMA
fetch path where prefill's KV cache is directly accessible from decode.

Run: python tests/lserve/test_cuda_ipc_handles.py

Requirements: 2 GPUs on same node (NVLink or PCIe P2P capable).
"""

import ctypes
import multiprocessing as mp
import sys

import torch


def producer_process(handle_queue: mp.Queue, result_queue: mp.Queue, device: int):
    """Prefill side: allocate tensor, export IPC handle, verify remote write."""
    try:
        torch.cuda.set_device(device)

        # Allocate a tensor with known data pattern
        num_elements = 1024
        tensor = torch.arange(
            num_elements, dtype=torch.float32, device=f"cuda:{device}"
        )
        print(
            f"[Producer] Allocated tensor on cuda:{device}, "
            f"shape={tensor.shape}, data_ptr=0x{tensor.data_ptr():x}"
        )

        # Export IPC handle using vLLM's existing wrapper
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        lib = CudaRTLibrary()
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(tensor.data_ptr()))
        handle_bytes = bytes(handle)
        print(f"[Producer] Exported IPC handle ({len(handle_bytes)} bytes)")

        # Send handle + metadata to consumer
        handle_queue.put(
            {
                "handle": handle_bytes,
                "shape": tuple(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": num_elements,
            }
        )

        # Wait for consumer to signal it has read the data
        msg = result_queue.get(timeout=30)
        assert msg == "read_ok", f"Consumer read failed: {msg}"
        print("[Producer] Consumer confirmed read success")

        # Now consumer will write to the shared memory
        msg = result_queue.get(timeout=30)
        assert msg == "write_done", f"Consumer write failed: {msg}"

        # Verify consumer's write is visible
        torch.cuda.synchronize()
        expected_val = 42.0
        actual = tensor[0].item()
        if abs(actual - expected_val) < 1e-6:
            print(f"[Producer] Verified consumer write: tensor[0] = {actual} ✓")
            handle_queue.put("ALL_PASS")
        else:
            print(
                f"[Producer] Write verification FAILED: "
                f"expected {expected_val}, got {actual}"
            )
            handle_queue.put("WRITE_VERIFY_FAIL")

    except Exception as e:
        print(f"[Producer] ERROR: {e}")
        import traceback

        traceback.print_exc()
        handle_queue.put(f"ERROR: {e}")


def consumer_process(handle_queue: mp.Queue, result_queue: mp.Queue, device: int):
    """Decode side: receive IPC handle, open it, read/write shared memory."""
    try:
        torch.cuda.set_device(device)

        # Receive handle from producer
        msg = handle_queue.get(timeout=30)
        handle_bytes = msg["handle"]
        shape = msg["shape"]
        numel = msg["numel"]
        print(
            f"[Consumer] Received IPC handle ({len(handle_bytes)} bytes) "
            f"for tensor shape={shape}"
        )

        # Open IPC handle
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()
        handle = cudaIpcMemHandle_t.from_buffer_copy(handle_bytes)
        mapped_ptr = lib.cudaIpcOpenMemHandle(handle)
        print(f"[Consumer] Opened IPC handle, mapped_ptr=0x{mapped_ptr.value:x}")

        # Create a tensor view from the mapped pointer
        # Use torch.tensor from the raw pointer via from_blob or storage
        mapped_tensor = torch.zeros(numel, dtype=torch.float32, device=f"cuda:{device}")
        # Copy from IPC pointer to our tensor to verify read
        lib.cudaMemcpy(
            ctypes.c_void_p(mapped_tensor.data_ptr()),
            mapped_ptr,
            numel * 4,  # float32 = 4 bytes
        )
        torch.cuda.synchronize()

        # Verify data matches expected pattern (0, 1, 2, ..., 1023)
        expected = torch.arange(numel, dtype=torch.float32, device=f"cuda:{device}")
        if torch.equal(mapped_tensor, expected):
            print(
                f"[Consumer] Read verification: PASS ✓ (first 5: {mapped_tensor[:5].tolist()})"
            )
            result_queue.put("read_ok")
        else:
            diff = (mapped_tensor - expected).abs().max().item()
            print(f"[Consumer] Read verification: FAIL (max_diff={diff})")
            result_queue.put(f"read_fail: max_diff={diff}")
            return

        # Write to shared memory (modify first element to 42.0)
        write_val = torch.tensor([42.0], dtype=torch.float32, device=f"cuda:{device}")
        lib.cudaMemcpy(
            mapped_ptr,
            ctypes.c_void_p(write_val.data_ptr()),
            4,  # 1 float32
        )
        torch.cuda.synchronize()
        print("[Consumer] Wrote 42.0 to shared memory[0]")
        result_queue.put("write_done")

    except Exception as e:
        print(f"[Consumer] ERROR: {e}")
        import traceback

        traceback.print_exc()
        result_queue.put(f"ERROR: {e}")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return 1

    num_gpus = torch.cuda.device_count()
    if num_gpus < 2:
        print(f"Need 2 GPUs, found {num_gpus}")
        return 1

    # Check P2P access
    can_access = torch.cuda.can_device_access_peer(0, 1)
    print(f"GPU 0 → GPU 1 peer access: {can_access}")
    if not can_access:
        print("WARNING: No peer access. IPC may still work via PCIe but TMA won't.")

    print(f"\n{'=' * 60}")
    print("CUDA IPC Handle Exchange Test")
    print(f"{'=' * 60}")
    print(f"GPU 0: {torch.cuda.get_device_name(0)}")
    print(f"GPU 1: {torch.cuda.get_device_name(1)}")
    print()

    # Test 1: Producer on GPU 0, Consumer on GPU 1
    print("--- Test: Producer GPU 0 → Consumer GPU 1 ---")
    handle_queue = mp.Queue()
    result_queue = mp.Queue()

    producer = mp.Process(target=producer_process, args=(handle_queue, result_queue, 0))
    consumer = mp.Process(target=consumer_process, args=(handle_queue, result_queue, 1))

    producer.start()
    consumer.start()

    producer.join(timeout=60)
    consumer.join(timeout=60)

    # Get final result
    try:
        final = handle_queue.get(timeout=5)
    except Exception:
        final = "TIMEOUT"

    print(f"\n{'=' * 60}")
    if final == "ALL_PASS":
        print("RESULT: ALL TESTS PASSED ✓")
        print("CUDA IPC cross-process GPU memory sharing works!")
        print("Ready for persistent kernel TMA store integration.")
        return 0
    else:
        print(f"RESULT: FAILED — {final}")
        return 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
