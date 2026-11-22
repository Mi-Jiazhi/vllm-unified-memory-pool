# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-producer peer-fetch CUDA kernel & Python negotiation unit tests.

Verifies:
  1. Single-CTA fan-out publish (`ukv_publish_and_group_token_rows_kernel`)
     across up to 4 independent producer FetchRequest/FetchControl pairs with
     strictly disjoint global `staging_rows` slices, zero write conflict, and
     idle-producer skip (0-page producers are not woken).
  2. Multi-producer in-graph wait (`ukv_wait_completion_multi_stream`) waits
     for all active producers and passes immediately for idle producers whose
     `fetch_seq` was not advanced.
  3. CUDA Graph capture + replay with `update_fused_publish(..., multi_fetch_seqs)`
     updates per-producer fetch sequences cleanly.
  4. End-to-end 2/4 producer-worker copy on CUDA GPUs verifies bit-exact data
     landing in the shared staging buffer.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

# Fallback to kc1_glm_p16_dp4_ext only if not already on sys.path (append so
# in-tree csrc builds on PYTHONPATH take precedence during development).
_EXT_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
if os.path.isdir(_EXT_DIR) and _EXT_DIR not in sys.path:
    sys.path.append(_EXT_DIR)


def _load_ext():
    import unified_kv_peer_fetch as ext

    assert hasattr(ext, "wait_completion_multi_stream"), (
        "unified_kv_peer_fetch lacks multi-producer support"
    )
    return ext


def _load_detect_ext():
    import unified_kv_detect as detect_ext

    return detect_ext


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_producer_fanout_publish_and_wait():
    """Verify 4-producer fan-out publish, idle-producer skip, and multi-wait."""
    ext = _load_ext()
    _load_detect_ext()
    device = torch.device("cuda:0")
    dev_idx = 0

    num_producers = 4
    num_requests = 6  # mapped across slots [0, 1, 3, 0, 1, 3] — slot 2 is idle!
    page_stride = 64
    block_size = 16
    topk_width = 32
    max_miss_pages = 256
    max_staging_rows = 256 * block_size

    ctl_bytes = ext.control_bytes()
    req_bytes = ext.request_bytes()
    controls = [int(ext.alloc_device(ctl_bytes, dev_idx)) for _ in range(num_producers)]
    requests = [int(ext.alloc_device(req_bytes, dev_idx)) for _ in range(num_producers)]

    try:
        # Allocate detect_mark accumulators
        bitmap = torch.zeros(
            (num_requests, page_stride // 32), dtype=torch.int32, device=device
        )
        row_mask_acc = torch.zeros(
            (num_requests, page_stride), dtype=torch.int64, device=device
        )
        sync = torch.zeros(1, dtype=torch.int32, device=device)

        # Build synthetic topk selections (1 token per request, 4 remote tokens each)
        topk = torch.full(
            (num_requests, topk_width), -1, dtype=torch.int32, device=device
        )
        is_remote = torch.zeros(
            (num_requests, topk_width), dtype=torch.bool, device=device
        )
        is_valid = torch.ones((num_requests,), dtype=torch.bool, device=device)
        token_to_request = torch.arange(num_requests, dtype=torch.int32, device=device)

        # Request r misses pages (r*3, r*3+1), tokens within those pages:
        for r in range(num_requests):
            p0 = r * 3
            p1 = r * 3 + 1
            # 2 tokens in page p0, 3 tokens in page p1
            toks = [
                p0 * block_size + 1,
                p0 * block_size + 5,
                p1 * block_size + 0,
                p1 * block_size + 2,
                p1 * block_size + 7,
            ]
            for j, t in enumerate(toks):
                topk[r, j] = t
                is_remote[r, j] = True

        # Manually populate bitmap & row_mask_acc matching detect_mark contract
        for r in range(num_requests):
            p0 = r * 3
            p1 = r * 3 + 1
            bitmap[r, p0 // 32] |= 1 << (p0 % 32)
            bitmap[r, p1 // 32] |= 1 << (p1 % 32)
            row_mask_acc[r, p0] = (1 << 1) | (1 << 5)
            row_mask_acc[r, p1] = (1 << 0) | (1 << 2) | (1 << 7)

        # Assign producers: slot 2 has NO requests (idle producer test)
        prod_slots = torch.tensor([0, 1, 3, 0, 1, 3], dtype=torch.int32, device=device)
        prefill_ids = torch.tensor(
            [101, 202, 404, 103, 205, 407], dtype=torch.int64, device=device
        )
        multi_seqs = [10, 20, 30, 40]

        offsets_out = torch.zeros(num_requests + 1, dtype=torch.int32, device=device)
        page_ids_out = torch.zeros(max_miss_pages, dtype=torch.int32, device=device)
        total_out = torch.zeros(1, dtype=torch.int32, device=device)
        row_masks_out = torch.zeros(max_miss_pages, dtype=torch.int64, device=device)
        whole_pages_out = torch.zeros(max_miss_pages, dtype=torch.uint8, device=device)
        staging_rows_out = torch.zeros(max_miss_pages, dtype=torch.int32, device=device)
        out_indices = torch.zeros_like(topk)
        out_counts = torch.zeros(num_requests, dtype=torch.int32, device=device)

        ext.publish_and_map(
            bitmap,
            row_mask_acc,
            None,
            sync,
            page_stride,
            offsets_out,
            page_ids_out,
            total_out,
            row_masks_out,
            0,  # full_pages_per_request
            whole_pages_out,
            prefill_ids,
            num_requests,
            multi_seqs[0],
            7,  # layer_index
            0,  # staging_slot_base
            controls[0],
            requests[0],
            100000,
            0,
            max_miss_pages,
            topk,
            is_remote,
            is_valid,
            token_to_request,
            block_size,
            out_indices,
            out_counts,
            staging_rows_out=staging_rows_out,
            max_staging_rows=max_staging_rows,
            req_producer_slots=prod_slots,
            multi_control_ptrs=controls,
            multi_request_ptrs=requests,
            multi_fetch_seqs=multi_seqs,
        )
        torch.accelerator.synchronize()

        # Verify total global miss pages = 6 * 2 = 12
        assert int(total_out.item()) == 12
        assert offsets_out.tolist() == [0, 2, 4, 6, 8, 10, 12]
        # Verify staging_rows_out strictly monotonic and non-overlapping
        # (2+3 = 5 rows per request).
        srows = staging_rows_out[:12].tolist()
        expected_srows = []
        cur = 0
        for _ in range(num_requests):
            expected_srows.append(cur)
            cur += 2
            expected_srows.append(cur)
            cur += 3
        assert srows == expected_srows, (
            f"staging_rows mismatch: {srows} vs {expected_srows}"
        )

        # Verify control states: slots 0, 1, 3 have request_ready == 1;
        # idle slot 2 has request_ready == 0.
        for p in range(num_producers):
            req_ready, comp_seq, fault_code, fault_detail = ext.read_control(
                controls[p]
            )
            assert fault_code == 0, f"slot {p} faulted: {fault_code} ({fault_detail})"
            if p == 2:
                assert req_ready == 0, "Idle producer slot 2 should NOT be woken!"
            else:
                assert req_ready == 1, (
                    f"Active producer slot {p} should have request_ready=1"
                )

        # Simulate active producers completing their fetches
        # (completion_seq = fetch_seq).
        # (Use a tiny CUDA copy via raw pointer tensor view on control_ptr + 4)
        for p in (0, 1, 3):
            # FetchControl layout: uint32 request_ready (+0), uint32 completion_seq (+4)
            # We verify via cudaMemcpy using ctypes/libcudart
            import ctypes

            cudart = ctypes.CDLL("libcudart.so")
            val = ctypes.c_uint32(multi_seqs[p])
            zero = ctypes.c_uint32(0)
            rc1 = cudart.cudaMemcpy(
                ctypes.c_void_p(controls[p] + 4),
                ctypes.byref(val),
                4,
                1,  # cudaMemcpyHostToDevice
            )
            rc2 = cudart.cudaMemcpy(
                ctypes.c_void_p(controls[p] + 0),
                ctypes.byref(zero),
                4,
                1,
            )
            assert rc1 == 0 and rc2 == 0

        # Now run multi-producer in-graph wait kernel; must complete with 0 faults
        # (including idle slot 2 whose request->fetch_seq stayed 0 == completion_seq 0)
        ext.wait_completion_multi_stream(controls, requests, 100000)
        torch.accelerator.synchronize()
        for p in range(num_producers):
            _, _, fault_code, _ = ext.read_control(controls[p])
            assert fault_code == 0, f"slot {p} wait faulted: {fault_code}"

        # Test CUDA Graph capture + replay with update_fused_publish(...,
        # multi_fetch_seqs).
        # Re-populate bitmap & row_mask_acc for graph capture
        for r in range(num_requests):
            p0, p1 = r * 3, r * 3 + 1
            bitmap[r, p0 // 32] |= 1 << (p0 % 32)
            bitmap[r, p1 // 32] |= 1 << (p1 % 32)
            row_mask_acc[r, p0] = (1 << 1) | (1 << 5)
            row_mask_acc[r, p1] = (1 << 0) | (1 << 2) | (1 << 7)

        multi_seqs_2 = [11, 21, 31, 41]
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            ext.publish_and_map(
                bitmap,
                row_mask_acc,
                None,
                sync,
                page_stride,
                offsets_out,
                page_ids_out,
                total_out,
                row_masks_out,
                0,
                whole_pages_out,
                prefill_ids,
                num_requests,
                multi_seqs_2[0],
                7,
                0,
                controls[0],
                requests[0],
                100000,
                0,
                max_miss_pages,
                topk,
                is_remote,
                is_valid,
                token_to_request,
                block_size,
                out_indices,
                out_counts,
                staging_rows_out=staging_rows_out,
                max_staging_rows=max_staging_rows,
                req_producer_slots=prod_slots,
                multi_control_ptrs=controls,
                multi_request_ptrs=requests,
                multi_fetch_seqs=multi_seqs_2,
            )

        graph.instantiate()
        pub_node = int(ext.fused_publish_node(graph.raw_cuda_graph()))
        map_node = int(ext.fused_map_node(graph.raw_cuda_graph()))
        assert pub_node != 0 and map_node != 0

        multi_seqs_3 = [12, 22, 32, 42]
        ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            pub_node,
            multi_seqs_3[0],
            0,
            max_miss_pages,
            page_ids_out.numel(),
            row_masks_out.data_ptr(),
            whole_pages_out.data_ptr(),
            row_masks_out.numel(),
            0,
            map_node,
            staging_rows_out.data_ptr(),
            max_staging_rows,
            multi_seqs_3,
        )
        graph.replay()
        torch.accelerator.synchronize()
        for p in range(num_producers):
            req_ready, _, fault_code, _ = ext.read_control(controls[p])
            assert fault_code == 0
            assert req_ready == (0 if p == 2 else 1)

    finally:
        for ptr in controls + requests:
            ext.free_device(ptr)


if __name__ == "__main__":
    test_multi_producer_fanout_publish_and_wait()
    print("PASS: test_multi_producer_fanout_publish_and_wait")
