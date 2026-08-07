# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end test: Persistent kernel fetch via IPC.

Spawns two processes (prefill + decode) on separate GPUs.
1. Exchange IPC handles (bidirectional)
2. Prefill launches persistent kernel
3. Decode initializes decode worker
4. Decode detects misses + fire_and_wait
5. Prefill's persistent kernel fetches pages → writes to decode's staging
6. Decode verifies fetched data

Run: python tests/lserve/test_pk_persistent_kernel.py

Requirements: 2 GPUs on same node, sm_90 (Hopper), compiled lserve_tma_fetch.
"""

import ctypes
import multiprocessing as mp
import sys
import time

import torch

# Constants
PK_MAX_MISS_PAGES = 4096
PK_SIGNAL_SLOTS = 8
ALIGN = 256
TOKENS_PER_BLOCK = 64

# Simulated model config
NUM_KV_BLOCKS = 128
PAGE_ELEMS = 1024  # per-page elements (must be divisible by TILE_C=64)
# PAGE_ELEMS = rows_per_page * 64, so rows_per_page = PAGE_ELEMS / 64 = 16
# rows_per_page must be divisible by TILE_R=16, so PAGE_ELEMS must be 64*16=1024 minimum


def prefill_process(
    prefill_to_decode: mp.Queue,
    decode_to_prefill: mp.Queue,
    result_queue: mp.Queue,
    device: int,
):
    """Prefill: allocate KV pool, launch persistent kernel, serve fetch requests."""
    try:
        torch.cuda.set_device(device)
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()
        sys_path_ext = "/root/mount_data/vllm-unified-memory-pool/csrc/lserve_tma_fetch"
        import sys

        sys.path.insert(0, sys_path_ext)
        import lserve_tma_fetch as ext

        # --- Create KV cache pool with known data ---
        kv_pool = torch.zeros(
            NUM_KV_BLOCKS, PAGE_ELEMS, dtype=torch.bfloat16, device=f"cuda:{device}"
        )
        # Fill each block with a unique pattern: block_id * 0.01
        for i in range(NUM_KV_BLOCKS):
            kv_pool[i, :] = float(i) * 0.01
        print(
            f"[Prefill] KV pool: {kv_pool.shape}, first block sum={kv_pool[0].sum().item():.4f}, "
            f"block 5 sum={kv_pool[5].sum().item():.4f}"
        )

        # --- Create block table (identity: logical page i = physical block i) ---
        max_pages_per_req = 64
        block_table = torch.arange(
            max_pages_per_req, dtype=torch.int32, device=f"cuda:{device}"
        ).unsqueeze(0)  # [1, 64]
        print(f"[Prefill] Block table: {block_table.shape}")

        # --- Allocate local signal + request buffers ---
        signal_in_bytes = PK_SIGNAL_SLOTS * 4
        request_buffer_bytes = (
            ctypes.sizeof(ctypes.c_char) * (16 + PK_MAX_MISS_PAGES) * 4 + 256
        )
        # Use a larger allocation to fit BatchFetchRequest struct (~16KB+)
        # BatchFetchRequest is: tag(4) + layer(4) + num_req(4) + total_miss(4) +
        #   offsets(257*4=1028) + miss_pages(4096*4=16384) = ~17428 bytes, align 128
        request_alloc_size = 32768  # generous for BatchFetchRequest
        signal_offset = 0
        request_offset = ((signal_in_bytes + ALIGN - 1) // ALIGN) * ALIGN
        total_alloc = request_offset + request_alloc_size

        alloc_ptr = lib.cudaMalloc(total_alloc)
        base_ptr = alloc_ptr.value
        lib.cudaMemset(ctypes.c_void_p(base_ptr), 0, total_alloc)
        local_signal_ptr = base_ptr + signal_offset
        local_request_ptr = base_ptr + request_offset
        print(
            f"[Prefill] Local buffers: signal@0x{local_signal_ptr:x}, request@0x{local_request_ptr:x}"
        )

        # Export IPC handle
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
        prefill_to_decode.put(
            {
                "handle": bytes(handle),
                "signal_in_offset": signal_offset,
                "request_buffer_offset": request_offset,
                "alloc_size": total_alloc,
            }
        )
        print("[Prefill] Sent IPC handle to decode")

        # --- Receive decode's IPC handle ---
        decode_payload = decode_to_prefill.get(timeout=30)
        decode_handle = cudaIpcMemHandle_t.from_buffer_copy(decode_payload["handle"])
        decode_base = lib.cudaIpcOpenMemHandle(decode_handle)
        decode_base_ptr = decode_base.value

        ipc_staging_ptr = decode_base_ptr + decode_payload["staging_offset"]
        ipc_completion_ptr = (
            decode_base_ptr + decode_payload["completion_signal_offset"]
        )
        page_size_bytes = decode_payload["page_size_bytes"]
        print(
            f"[Prefill] Opened decode's handle: staging=0x{ipc_staging_ptr:x}, "
            f"completion=0x{ipc_completion_ptr:x}, page_size={page_size_bytes}"
        )

        # --- Launch persistent kernel ---
        ext.init_prefill_worker_ipc(
            kv_pool,
            block_table,
            ipc_staging_ptr,
            ipc_completion_ptr,
            local_signal_ptr,
            local_request_ptr,
            page_size_bytes,
            PK_MAX_MISS_PAGES,
            4,  # num_sms
            128,  # block_threads
        )
        print("[Prefill] Persistent kernel launched!")

        # Signal decode that we're ready
        prefill_to_decode.put("PREFILL_READY")

        # --- Wait for decode to finish ---
        msg = decode_to_prefill.get(timeout=60)
        print(f"[Prefill] Received from decode: {msg}")

        # Shutdown
        ext.shutdown_worker()
        print("[Prefill] Persistent kernel shut down")

        if msg == "DECODE_PASS":
            result_queue.put("PREFILL_PASS")
        else:
            result_queue.put(f"PREFILL_FAIL: decode reported {msg}")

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
    """Decode: allocate staging, init worker, run detect_misses + fire_and_wait."""
    try:
        torch.cuda.set_device(device)
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        lib = CudaRTLibrary()
        sys_path_ext = "/root/mount_data/vllm-unified-memory-pool/csrc/lserve_tma_fetch"
        import sys

        sys.path.insert(0, sys_path_ext)
        import lserve_tma_fetch as ext

        page_size_bytes = PAGE_ELEMS * 2  # bfloat16 = 2 bytes

        # --- Allocate local staging + completion ---
        staging_bytes = PK_MAX_MISS_PAGES * page_size_bytes
        completion_bytes = PK_SIGNAL_SLOTS * 4
        staging_offset = 0
        completion_offset = ((staging_bytes + ALIGN - 1) // ALIGN) * ALIGN
        total_alloc = completion_offset + completion_bytes

        alloc_ptr = lib.cudaMalloc(total_alloc)
        base_ptr = alloc_ptr.value
        lib.cudaMemset(ctypes.c_void_p(base_ptr), 0, total_alloc)
        local_staging_ptr = base_ptr + staging_offset
        local_completion_ptr = base_ptr + completion_offset
        print(
            f"[Decode] Local buffers: staging@0x{local_staging_ptr:x} ({staging_bytes} bytes), "
            f"completion@0x{local_completion_ptr:x}"
        )

        # Export IPC handle
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base_ptr))
        decode_to_prefill.put(
            {
                "handle": bytes(handle),
                "staging_offset": staging_offset,
                "completion_signal_offset": completion_offset,
                "staging_bytes": staging_bytes,
                "page_size_bytes": page_size_bytes,
                "max_miss_pages": PK_MAX_MISS_PAGES,
                "alloc_size": total_alloc,
            }
        )
        print("[Decode] Sent IPC handle to prefill")

        # --- Receive prefill's IPC handle ---
        prefill_payload = prefill_to_decode.get(timeout=30)
        prefill_handle = cudaIpcMemHandle_t.from_buffer_copy(prefill_payload["handle"])
        prefill_base = lib.cudaIpcOpenMemHandle(prefill_handle)
        prefill_base_ptr = prefill_base.value

        ipc_signal_ptr = prefill_base_ptr + prefill_payload["signal_in_offset"]
        ipc_request_ptr = prefill_base_ptr + prefill_payload["request_buffer_offset"]
        print(
            f"[Decode] Opened prefill's handle: signal=0x{ipc_signal_ptr:x}, "
            f"request=0x{ipc_request_ptr:x}"
        )

        # --- Init decode worker ---
        ext.init_decode_worker_ipc(
            ipc_signal_ptr,
            ipc_request_ptr,
            local_staging_ptr,
            local_completion_ptr,
            device,
        )
        print("[Decode] Decode worker initialized")

        # Wait for prefill to be ready
        msg = prefill_to_decode.get(timeout=30)
        assert msg == "PREFILL_READY", f"Expected PREFILL_READY, got {msg}"
        print("[Decode] Prefill is ready, starting fetch test")

        # --- Simulate a fetch: some pages are "remote" ---
        # Block table with some remote pages (block_id = -1)
        num_requests = 1
        max_table_len = 64
        block_tables = torch.arange(
            max_table_len, dtype=torch.int32, device=f"cuda:{device}"
        ).unsqueeze(0)  # [1, 64] — all local initially

        # Mark pages 3, 7, 10 as remote
        remote_pages = [3, 7, 10]
        for p in remote_pages:
            block_tables[0, p] = -1

        # Selected pages for attention (includes both local and remote)
        budget = 8
        selected_pages = torch.tensor(
            [[0, 2, 3, 5, 7, 8, 10, 12]], dtype=torch.int32, device=f"cuda:{device}"
        )

        context_lens = torch.tensor(
            [max_table_len * TOKENS_PER_BLOCK],
            dtype=torch.int32,
            device=f"cuda:{device}",
        )
        row_to_request = torch.zeros(1, dtype=torch.int32, device=f"cuda:{device}")

        print(f"[Decode] Block table: remote pages = {remote_pages}")
        print(f"[Decode] Selected pages: {selected_pages.cpu().tolist()}")

        # --- Run detect_misses ---
        request_tag = 1
        layer_idx = 0
        ext.launch_detect_misses(
            block_tables,
            selected_pages,
            context_lens,
            row_to_request,
            TOKENS_PER_BLOCK,
            request_tag,
            layer_idx,
        )
        torch.cuda.synchronize()
        miss_count = ext.get_total_miss_count()
        print(f"[Decode] detect_misses done: miss_count = {miss_count}")
        assert miss_count == len(remote_pages), (
            f"Expected {len(remote_pages)} misses, got {miss_count}"
        )

        # --- Run fire_and_wait ---
        print("[Decode] Launching fire_and_wait (signaling prefill)...")
        t0 = time.perf_counter()
        ext.launch_fire_and_wait(request_tag, 1000000)  # 1M iters ~100ms timeout
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # Check status
        error_code, last_tag = ext.get_fetch_status()
        print(
            f"[Decode] fire_and_wait done in {(t1 - t0) * 1000:.2f}ms: "
            f"error={error_code}, last_tag={last_tag}"
        )

        if error_code != 0:
            print(f"[Decode] FAILED: error_code={error_code}")
            decode_to_prefill.put(f"FAIL_ERROR_{error_code}")
            result_queue.put(f"DECODE_FAIL: error={error_code}")
            return

        # --- Verify staging buffer has correct data ---
        # Pages 3, 7, 10 should have been fetched from prefill's KV pool
        # Each page has PAGE_ELEMS bfloat16 elements
        # Page N in prefill pool has value N * 0.01 everywhere
        staging_tensor = torch.zeros(
            miss_count, PAGE_ELEMS, dtype=torch.bfloat16, device=f"cuda:{device}"
        )
        # Copy from raw staging pointer to tensor
        cuda_rt = ctypes.CDLL("libcudart.so")
        cuda_memcpy = cuda_rt.cudaMemcpy
        cuda_memcpy.restype = ctypes.c_int
        cuda_memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        copy_bytes = miss_count * PAGE_ELEMS * 2
        ret = cuda_memcpy(
            ctypes.c_void_p(staging_tensor.data_ptr()),
            ctypes.c_void_p(local_staging_ptr),
            ctypes.c_size_t(copy_bytes),
            ctypes.c_int(3),
        )
        torch.cuda.synchronize()

        # Verify each fetched page
        all_pass = True
        for slot_idx, page_id in enumerate(remote_pages):
            expected_val = page_id * 0.01
            actual_mean = staging_tensor[slot_idx].float().mean().item()
            match = abs(actual_mean - expected_val) < 0.001
            status = "✓" if match else "✗"
            print(
                f"[Decode] Staging slot {slot_idx} (page {page_id}): "
                f"mean={actual_mean:.4f}, expected={expected_val:.4f} {status}"
            )
            if not match:
                all_pass = False

        if all_pass:
            print("[Decode] ALL STAGING DATA VERIFIED ✓")
            decode_to_prefill.put("DECODE_PASS")
            result_queue.put("DECODE_PASS")
        else:
            print("[Decode] STAGING DATA MISMATCH ✗")
            decode_to_prefill.put("DECODE_FAIL")
            result_queue.put("DECODE_FAIL")

    except Exception as e:
        import traceback

        traceback.print_exc()
        decode_to_prefill.put(f"DECODE_ERROR: {e}")
        result_queue.put(f"DECODE_ERROR: {e}")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return 1

    num_gpus = torch.cuda.device_count()
    if num_gpus < 2:
        print(f"Need 2 GPUs, found {num_gpus}")
        return 1

    # Check sm_90
    cap = torch.cuda.get_device_capability(0)
    if cap[0] < 9:
        print(f"Need sm_90 (Hopper), GPU 0 is sm_{cap[0]}{cap[1]}")
        return 1

    print(f"\n{'=' * 60}")
    print("Persistent Kernel End-to-End Test (IPC Mode)")
    print(f"{'=' * 60}")
    print(f"GPU 0 (prefill): {torch.cuda.get_device_name(0)}")
    print(f"GPU 1 (decode):  {torch.cuda.get_device_name(1)}")
    print(f"KV pool: {NUM_KV_BLOCKS} blocks × {PAGE_ELEMS} elems (bf16)")
    print(f"Page size: {PAGE_ELEMS * 2} bytes")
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

    prefill.join(timeout=120)
    decode.join(timeout=120)

    results = []
    while not result_queue.empty():
        results.append(result_queue.get_nowait())

    print(f"\n{'=' * 60}")
    print(f"Results: {results}")
    if "PREFILL_PASS" in results and "DECODE_PASS" in results:
        print("PERSISTENT KERNEL E2E TEST PASSED ✓")
        print()
        print("Validated full flow:")
        print("  1. Bidirectional IPC handle exchange")
        print("  2. Prefill persistent kernel launched (4 SMs)")
        print("  3. Decode detect_misses found remote pages")
        print("  4. fire_and_wait signaled prefill via IPC")
        print("  5. Persistent kernel gathered pages from KV pool")
        print("  6. TMA stored to decode's staging via IPC (NVLink)")
        print("  7. Decode verified correct data in staging buffer")
        return 0
    else:
        print(f"FAILED: {results}")
        return 1


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
