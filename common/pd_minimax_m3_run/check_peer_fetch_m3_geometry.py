#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drive the peer-fetch copy engine with the MiniMax M3 page geometry.

One process, two GPUs: a simulated producer partial region (57 block-sparse
layer slots of one 64 KiB K+V page, TP4 bf16) and a decode staging arena. Each
round publishes one 16-page block selection per (request, KV head) row as
first-token indices, waits for completion and byte-checks every copied page.

    .venv/bin/python pd_minimax_m3_run/check_peer_fetch_m3_geometry.py
"""

from __future__ import annotations

import argparse
import time

import torch

PAGE_TOKENS = 128
PAYLOAD_BYTES = 2 * PAGE_TOKENS * 128 * 2
NUM_LAYERS = 57
FRAME_STRIDE_BYTES = PAYLOAD_BYTES * NUM_LAYERS
TOPK_BLOCKS = 16
SLOT_WAIT_ITERS = 20_000_000
COMPLETION_WAIT_ITERS = 200_000_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill-device", type=int, default=0)
    parser.add_argument("--decode-device", type=int, default=4)
    parser.add_argument("--copy-mode", type=int, default=0)
    parser.add_argument("--no-tma", action="store_true")
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--pages", type=int, default=92)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--staging-pages", type=int, default=256)
    parser.add_argument("--partitions", type=int, default=2)
    parser.add_argument("--pool-blocks", type=int, default=0)
    args = parser.parse_args()

    import unified_kv_peer_fetch as ext

    torch.manual_seed(0)
    prefill = torch.device(f"cuda:{args.prefill_device}")
    decode = torch.device(f"cuda:{args.decode_device}")
    num_blocks = max(args.pool_blocks, args.requests * args.pages + 8)
    first_block = num_blocks - args.requests * args.pages
    packed = torch.empty(
        num_blocks * FRAME_STRIDE_BYTES, dtype=torch.uint8, device=prefill
    )
    tail = packed[first_block * FRAME_STRIDE_BYTES :]
    tail.copy_(torch.randint(0, 255, tail.shape, dtype=torch.uint8, device=prefill))
    layer_offsets = [i * PAYLOAD_BYTES for i in range(NUM_LAYERS)]
    with torch.accelerator.device_index(decode.index):
        control_ptr = int(ext.alloc_device(int(ext.control_bytes()), decode.index))
        request_ptr = int(ext.alloc_device(int(ext.request_bytes()), decode.index))
        staging = torch.zeros(
            args.partitions * args.staging_pages * PAYLOAD_BYTES,
            dtype=torch.uint8,
            device=decode,
        )
    ext.prefill_start_worker(
        prefill.index,
        decode.index,
        control_ptr,
        request_ptr,
        int(staging.data_ptr()),
        staging.numel(),
        int(packed.data_ptr()),
        packed.numel(),
        layer_offsets,
        FRAME_STRIDE_BYTES,
        PAYLOAD_BYTES,
        PAYLOAD_BYTES,
        256,
        256,
        not args.no_tma,
        args.copy_mode,
        4,
        128,
    )
    rows_by_request = []
    for r in range(args.requests):
        rows = (
            torch.randperm(args.pages, dtype=torch.int32) + first_block + r * args.pages
        )
        rows_by_request.append(rows)
        ext.prefill_install_request(r + 1, rows)

    worst_ms = 0.0
    try:
        with torch.accelerator.device_index(decode.index):
            for round_index in range(args.rounds):
                layer = round_index % NUM_LAYERS
                # Head-major rows, as the decode flattens [heads, tokens, topk].
                blocks = torch.stack(
                    [
                        torch.randperm(args.pages)[:TOPK_BLOCKS]
                        for _ in range(args.kv_heads)
                        for _ in range(args.requests)
                    ]
                ).to(torch.int32)
                topk = blocks * PAGE_TOKENS
                is_remote = torch.rand(topk.shape) < 0.6
                token_to_request = torch.arange(
                    args.requests, dtype=torch.int32, device=decode
                ).repeat(args.kv_heads)
                prefill_ids = torch.arange(
                    1, args.requests + 1, dtype=torch.int64, device=decode
                )
                slot_base = (round_index % args.partitions) * args.staging_pages
                start = time.perf_counter()
                offsets, page_ids, total = ext.build_and_publish_plan(
                    topk.to(decode),
                    is_remote.to(decode),
                    None,
                    token_to_request,
                    prefill_ids,
                    args.requests,
                    PAGE_TOKENS,
                    round_index + 1,
                    layer,
                    control_ptr,
                    request_ptr,
                    SLOT_WAIT_ITERS,
                    0,
                    slot_base,
                )
                ext.wait_completion(
                    control_ptr, round_index + 1, COMPLETION_WAIT_ITERS, 0
                )
                torch.accelerator.synchronize(decode)
                elapsed_ms = (time.perf_counter() - start) * 1e3
                worst_ms = max(worst_ms, elapsed_ms)
                _, completion_seq, fault_code, fault_detail = ext.read_control(
                    control_ptr
                )
                if fault_code != 0 or int(completion_seq) != round_index + 1:
                    raise RuntimeError(
                        f"round {round_index} layer {layer}: fault={fault_code} "
                        f"detail={fault_detail} completion={completion_seq} "
                        f"after {elapsed_ms:.1f} ms"
                    )
                offsets = offsets.cpu()
                page_ids = page_ids.cpu()
                n = int(total.item())
                # A page selected by several heads of one request is fetched once.
                expected_pages = sum(
                    len(
                        {
                            page
                            for row in range(r, len(blocks), args.requests)
                            for page in blocks[row][is_remote[row]].tolist()
                        }
                    )
                    for r in range(args.requests)
                )
                if n != expected_pages:
                    raise RuntimeError(
                        f"round {round_index}: fetched {n} pages, expected "
                        f"{expected_pages} distinct remote pages"
                    )
                for index in range(n):
                    request = int(
                        torch.searchsorted(offsets[1:], index, right=True).item()
                    )
                    block = int(rows_by_request[request][int(page_ids[index])])
                    begin = block * FRAME_STRIDE_BYTES + layer * PAYLOAD_BYTES
                    src = packed[begin : begin + PAYLOAD_BYTES].to(decode)
                    slot = slot_base + index
                    dst = staging[slot * PAYLOAD_BYTES : (slot + 1) * PAYLOAD_BYTES]
                    if not torch.equal(src, dst):
                        raise RuntimeError(
                            f"round {round_index} layer {layer}: page {index} "
                            f"(request {request}, block {block}) mismatched"
                        )
                if round_index % 50 == 0:
                    print(
                        f"round {round_index} layer {layer}: {n} pages "
                        f"{elapsed_ms:.2f} ms ok",
                        flush=True,
                    )
    finally:
        ext.prefill_stop_worker()
        ext.free_device(control_ptr)
        ext.free_device(request_ptr)
    print(f"all {args.rounds} rounds verified; worst round {worst_ms:.2f} ms")


if __name__ == "__main__":
    main()
