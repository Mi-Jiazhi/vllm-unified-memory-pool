#!/usr/bin/env python
"""Measure the Unified KV peer-fetch persistent kernel's transfer bandwidth.

Drives the producer-side persistent copy engine (csrc/unified_kv_peer_fetch)
with the miss page set captured at the t5 steady-state snapshot, copying one
CSA layer's KV pages from a simulated prefill packed allocation to a decode
staging arena across GPUs, and reports the effective transfer bandwidth.

The real deployment spans three processes (decode worker -> MPS copy-engine
child -> producer GPU); this benchmark collapses them into one process over
two GPUs, which keeps the wire identical -- the persistent kernel still reads
the packed KV through one GPU's SMs and writes the staging arena on the peer
GPU over the same P2P path -- while making the setup self-contained.

Usage:
    .vllm/bin/python pd_dsv4_run/bench_peer_fetch_bandwidth.py \
        --snapshot /tmp/ukv_miss_trace_bs24_token5_snapshot.json \
        --layer 16 --prefill-device 0 --decode-device 4

Geometry mirrors the production DeepSeek V4 page-16 CSA layout (validated in
nixl/base_worker.py): payload=9344B, slot=9792B per page per layer, 21 CSA
layers packed per frame.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

STORAGE_BLOCK_SIZE = 16
PAYLOAD_BYTES = 9344
SLOT_BYTES = 9792
# CSA (compress_ratio == 4) model layers 2,4,...,42.
NUM_CSA_LAYERS = 21
FRAME_STRIDE_BYTES = SLOT_BYTES * NUM_CSA_LAYERS
FIRST_CSA_LAYER = 2
MAX_MISS_PAGES = 8192
SLOT_WAIT_ITERS = 20_000_000
COMPLETION_WAIT_ITERS = 200_000_000


def csa_ordinal(model_layer: int) -> int:
    if model_layer < FIRST_CSA_LAYER or (model_layer - FIRST_CSA_LAYER) % 2:
        raise ValueError(
            f"layer {model_layer} is not a CSA layer "
            f"(even layers {FIRST_CSA_LAYER}..{FIRST_CSA_LAYER + 2 * (NUM_CSA_LAYERS - 1)})"
        )
    return (model_layer - FIRST_CSA_LAYER) // 2


def load_snapshot(path: str, layer: int) -> list[dict]:
    with open(path) as fh:
        snapshot = json.load(fh)
    entries = snapshot.get(str(layer))
    if not entries:
        raise ValueError(f"snapshot {path} has no entries for layer {layer}")
    return entries


def fill_packed(packed: torch.Tensor) -> None:
    """Deterministic per-byte pattern so copies can be verified exactly."""
    words = packed.view(torch.int32)
    chunk = 64 * 1024 * 1024  # 256 MiB of int32 per chunk
    generator = torch.Generator(device="cpu").manual_seed(0x5EED)
    for start in range(0, words.numel(), chunk):
        end = min(start + chunk, words.numel())
        block = torch.randint(
            0, 2**30, (end - start,), generator=generator, dtype=torch.int32
        )
        words[start:end].copy_(block, non_blocking=True)


def build_publish_tensors(
    entries: list[dict],
    replicas: int,
    device: torch.device,
    producer_id_start: int = 1,
):
    """Reconstruct the decode-side publish inputs from the t5 snapshot.

    Each request contributes one query row of the original top-k (512 wide):
    the recorded miss token ids carry is_remote=True; the remaining width is
    filled with non-remote entries, which the plan builder ignores.

    Producer ids follow ``k * len(entries) + i + producer_id_start`` for
    replica k / snapshot entry i, matching the ids installed in main().
    """
    rows: list[int] = []
    remote_flags: list[bool] = []
    producer_ids: list[int] = []
    width = max(len(e["miss_token_ids"]) for e in entries)
    producer_id = producer_id_start - 1
    for _ in range(replicas):
        for entry in entries:
            producer_id += 1
            miss = entry["miss_token_ids"]
            rows.append(miss + [0] * (width - len(miss)))
            remote_flags.append([True] * len(miss) + [False] * (width - len(miss)))
            producer_ids.append(producer_id)
    topk = torch.tensor(rows, dtype=torch.int32, device=device)
    is_remote = torch.tensor(remote_flags, dtype=torch.bool, device=device)
    token_to_request = torch.arange(topk.shape[0], dtype=torch.int32, device=device)
    prefill_request_ids = torch.tensor(producer_ids, dtype=torch.int64, device=device)
    return {
        "topk_indices": topk,
        "is_remote": is_remote,
        "token_to_request": token_to_request,
        "prefill_request_ids": prefill_request_ids,
        "producer_ids": producer_ids,
        "topk_width": width,
    }


def run_round(
    ext,
    tensors: dict,
    *,
    layer_ordinal: int,
    control_ptr: int,
    request_ptr: int,
    fetch_seq: int,
    device: torch.device,
) -> tuple[float, float, int, torch.Tensor, torch.Tensor]:
    """One publish -> copy -> completion-wait round; returns timings and plan.

    ``fetch_seq`` must be globally unique across the whole process: the
    completion wait matches on equality, so a reused sequence number returns
    immediately without waiting for the copy.
    """
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    host_start = time.perf_counter()
    start_ev.record()
    offsets, page_ids, total = ext.build_and_publish_plan(
        tensors["topk_indices"],
        tensors["is_remote"],
        None,
        tensors["token_to_request"],
        tensors["prefill_request_ids"],
        tensors["prefill_request_ids"].shape[0],
        STORAGE_BLOCK_SIZE,
        fetch_seq,
        layer_ordinal,
        control_ptr,
        request_ptr,
        SLOT_WAIT_ITERS,
        0,
        0,
    )
    ext.wait_completion(control_ptr, fetch_seq, COMPLETION_WAIT_ITERS, 0)
    end_ev.record()
    end_ev.synchronize()
    gpu_ms = start_ev.elapsed_time(end_ev)
    host_ms = (time.perf_counter() - host_start) * 1e3
    request_ready, completion_seq, fault_code, fault_detail = ext.read_control(
        control_ptr
    )
    if fault_code != 0:
        raise RuntimeError(
            f"peer fetch faulted: code={fault_code} detail={fault_detail}"
        )
    if int(completion_seq) != fetch_seq:
        raise RuntimeError(
            f"completion seq {completion_seq} != fetch seq {fetch_seq}"
        )
    return gpu_ms, host_ms, int(total.item()), offsets, page_ids


def verify_round(
    packed: torch.Tensor,
    staging: torch.Tensor,
    page_ids: torch.Tensor,
    offsets: torch.Tensor,
    block_base: list[int],
    layer_ordinal: int,
    sample: int,
) -> int:
    """Byte-compare a sample of copied pages against the packed source."""
    total = int(offsets[-1].item())
    checked = 0
    step = max(1, total // sample)
    layer_offset = layer_ordinal * SLOT_BYTES
    for page_index in range(0, total, step):
        request_index = int(
            torch.searchsorted(offsets[1:].contiguous(), page_index, right=True).item()
        )
        logical_page = int(page_ids[page_index].item())
        block = block_base[request_index] + logical_page
        dst = staging[
            page_index * SLOT_BYTES : page_index * SLOT_BYTES + PAYLOAD_BYTES
        ]
        src = packed[
            block * FRAME_STRIDE_BYTES
            + layer_offset : block * FRAME_STRIDE_BYTES
            + layer_offset
            + PAYLOAD_BYTES
        ].to(dst.device)
        if not torch.equal(src, dst):
            raise RuntimeError(
                f"page {page_index} (request {request_index}, logical page "
                f"{logical_page}, block {block}) mismatched after copy"
            )
        checked += 1
    return checked


def bench_mode(
    ext,
    name: str,
    tensors: dict,
    *,
    layer_ordinal: int,
    control_ptr: int,
    request_ptr: int,
    rounds: int,
    warmup: int,
    device: torch.device,
    packed: torch.Tensor,
    staging: torch.Tensor,
    block_base: list[int],
    verify: bool,
    seq_counter: list[int],
) -> dict:
    def next_seq() -> int:
        seq_counter[0] += 1
        return seq_counter[0]

    for _ in range(warmup):
        run_round(
            ext,
            tensors,
            layer_ordinal=layer_ordinal,
            control_ptr=control_ptr,
            request_ptr=request_ptr,
            fetch_seq=next_seq(),
            device=device,
        )
    # Verify one quiet round (no back-to-back overwrite race).
    if verify:
        gpu_ms, _, total, offsets, page_ids = run_round(
            ext,
            tensors,
            layer_ordinal=layer_ordinal,
            control_ptr=control_ptr,
            request_ptr=request_ptr,
            fetch_seq=next_seq(),
            device=device,
        )
        checked = verify_round(
            packed, staging, page_ids, offsets, block_base, layer_ordinal, sample=32
        )
    else:
        checked = 0

    gpu_times: list[float] = []
    host_times: list[float] = []
    total_pages = 0
    for _ in range(rounds):
        gpu_ms, host_ms, pages, _, _ = run_round(
            ext,
            tensors,
            layer_ordinal=layer_ordinal,
            control_ptr=control_ptr,
            request_ptr=request_ptr,
            fetch_seq=next_seq(),
            device=device,
        )
        gpu_times.append(gpu_ms)
        host_times.append(host_ms)
        total_pages = pages
    gpu_times.sort()
    bytes_per_round = total_pages * PAYLOAD_BYTES
    mean_gpu = sum(gpu_times) / len(gpu_times)
    return {
        "mode": name,
        "requests": int(tensors["prefill_request_ids"].shape[0]),
        "pages": total_pages,
        "bytes_per_round": bytes_per_round,
        "gpu_ms_mean": mean_gpu,
        "gpu_ms_p50": gpu_times[len(gpu_times) // 2],
        "gpu_ms_min": gpu_times[0],
        "gpu_ms_max": gpu_times[-1],
        "host_ms_mean": sum(host_times) / len(host_times),
        "bandwidth_gbs_mean": bytes_per_round / (mean_gpu * 1e-3) / 1e9,
        "bandwidth_gbs_best": bytes_per_round / (gpu_times[0] * 1e-3) / 1e9,
        "verified_pages": checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        default="/tmp/ukv_miss_trace_bs24_token5_snapshot.json",
        help="t5 miss snapshot JSON from the miss-trace run",
    )
    parser.add_argument("--layer", type=int, default=16, help="CSA model layer")
    parser.add_argument("--prefill-device", type=int, default=0)
    parser.add_argument("--decode-device", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--no-tma", action="store_true", help="use the scalar copy path"
    )
    parser.add_argument(
        "--copy-mode",
        type=int,
        default=0,
        choices=(0, 1, 2, 3, 4, 5, 6, 7),
        help="0=legacy sync TMA, 1=pipelined pure TMA, 2=hybrid LDG+TMA "
        "store, 3=pipelined 1D bulk, 4=hybrid LDG+1D bulk store, "
        "5=warp-specialized 1D bulk, 6=producer/consumer 1D bulk, "
        "7=split load/store issue warps",
    )
    parser.add_argument(
        "--ctas", type=int, default=4, help="persistent copy-engine CTAs"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=128,
        help="threads per persistent CTA (mode 5: workers = threads/32)",
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="skip data verification"
    )
    parser.add_argument(
        "--skip-single",
        action="store_true",
        help="skip the per-request mode (one request per fetch round)",
    )
    args = parser.parse_args()

    torch.cuda.init()
    entries = load_snapshot(args.snapshot, args.layer)
    layer_ordinal = csa_ordinal(args.layer)
    prefill_dev = torch.device(f"cuda:{args.prefill_device}")
    decode_dev = torch.device(f"cuda:{args.decode_device}")

    import unified_kv_peer_fetch as ext

    # --- producer side: packed KV over per-request physical block ranges ---
    pages_per_request = [max(e["miss_page_ids"]) + 1 for e in entries]
    block_base: list[int] = []
    next_block = 0
    for pages in pages_per_request:
        block_base.append(next_block)
        next_block += pages
    num_blocks = next_block
    packed_bytes = num_blocks * FRAME_STRIDE_BYTES
    with torch.cuda.device(prefill_dev):
        packed = torch.empty(packed_bytes, dtype=torch.uint8, device=prefill_dev)
        fill_packed(packed)
        torch.cuda.synchronize(prefill_dev)
    layer_offsets = [ordinal * SLOT_BYTES for ordinal in range(NUM_CSA_LAYERS)]

    # --- decode side: control, request, staging arena ---
    with torch.cuda.device(decode_dev):
        control_ptr = int(ext.alloc_device(int(ext.control_bytes()), args.decode_device))
        request_ptr = int(ext.alloc_device(int(ext.request_bytes()), args.decode_device))
        staging = torch.zeros(MAX_MISS_PAGES * SLOT_BYTES, dtype=torch.uint8, device=decode_dev)
    staging_bytes = staging.numel()

    # --- install each request's logical->physical page table ---
    # (must follow prefill_start_worker: install requires a running engine)
    ext.prefill_start_worker(
        args.prefill_device,
        args.decode_device,
        control_ptr,
        request_ptr,
        int(staging.data_ptr()),
        staging_bytes,
        int(packed.data_ptr()),
        packed_bytes,
        layer_offsets,
        FRAME_STRIDE_BYTES,
        PAYLOAD_BYTES,
        SLOT_BYTES,
        256,
        MAX_MISS_PAGES,
        not args.no_tma,
        args.copy_mode,
        args.ctas,
        args.threads,
    )
    pages_per_round = sum(len(e["miss_page_ids"]) for e in entries)
    max_replicas = max(1, MAX_MISS_PAGES // max(1, pages_per_round))
    try:
        for replica in range(max_replicas):
            for index, pages in enumerate(pages_per_request):
                rows = torch.arange(
                    block_base[index], block_base[index] + pages, dtype=torch.int32
                )
                ext.prefill_install_request(replica * len(entries) + index + 1, rows)
        results = []
        seq_counter = [0]
        with torch.cuda.device(decode_dev):
            if not args.skip_single:
                # Real t5 granularity: each request's decode step fetched only
                # its own ~116 miss pages (observed num_decodes == 1).
                for index, entry in enumerate(entries):
                    tensors = build_publish_tensors(
                        [entry], 1, decode_dev, producer_id_start=index + 1
                    )
                    result = bench_mode(
                        ext,
                        f"single:{entry['request_id'][-12:]}",
                        tensors,
                        layer_ordinal=layer_ordinal,
                        control_ptr=control_ptr,
                        request_ptr=request_ptr,
                        rounds=max(3, args.rounds // len(entries)),
                        warmup=2,
                        device=decode_dev,
                        packed=packed,
                        staging=staging,
                        block_base=[block_base[index]],
                        verify=False,
                        seq_counter=seq_counter,
                    )
                    results.append(result)
                singles = [r for r in results if r["mode"].startswith("single:")]
                print(
                    f"[single] {len(singles)} requests x "
                    f"{singles[0]['pages']} pages avg: "
                    f"gpu {sum(r['gpu_ms_mean'] for r in singles) / len(singles):.3f} ms, "
                    f"bw {sum(r['bandwidth_gbs_mean'] for r in singles) / len(singles):.2f} GB/s"
                )

            # Batched: all 24 requests in one fetch round (what a lockstep
            # bs=24 decode step would publish).
            tensors = build_publish_tensors(entries, 1, decode_dev)
            results.append(
                bench_mode(
                    ext,
                    "batch",
                    tensors,
                    layer_ordinal=layer_ordinal,
                    control_ptr=control_ptr,
                    request_ptr=request_ptr,
                    rounds=args.rounds,
                    warmup=args.warmup,
                    device=decode_dev,
                    packed=packed,
                    staging=staging,
                    block_base=list(block_base),
                    verify=not args.no_verify,
                    seq_counter=seq_counter,
                )
            )

            # Saturated: replicate the request set until the 8192-page plan
            # cap, to expose the engine's steady-state copy rate.
            pages_per_round = sum(
                len(e["miss_page_ids"]) for e in entries
            )
            replicas = max(1, MAX_MISS_PAGES // max(1, pages_per_round))
            tensors = build_publish_tensors(entries, replicas, decode_dev)
            results.append(
                bench_mode(
                    ext,
                    f"saturated(x{replicas})",
                    tensors,
                    layer_ordinal=layer_ordinal,
                    control_ptr=control_ptr,
                    request_ptr=request_ptr,
                    rounds=args.rounds,
                    warmup=args.warmup,
                    device=decode_dev,
                    packed=packed,
                    staging=staging,
                    block_base=list(block_base) * replicas,
                    verify=False,
                    seq_counter=seq_counter,
                )
            )
    finally:
        if os.environ.get("UKV_DEBUG_TIMING"):
            times = ext.debug_times().tolist()
            if times[31]:
                batches = times[30] or 1
                pgs = times[31]
                print("mode3 cycles/page: resolve_phase=%.0f issue_loop=%.0f "
                      "mbar_wait=%.0f store_issue=%.0f pacing=%.0f "
                      "(batches=%.0f pages=%.0f)"
                      % (times[25] / batches, times[26] / pgs, times[27] / pgs,
                         times[28] / pgs, times[29] / pgs, batches, pgs))
                print("raw slots 25-31:", times[25:32])
            elif times[7]:
                print("debug_times cycles/page: wake=%.0f snapshot=%.0f "
                      "lookup=%.0f copy=%.0f loadwait=%.0f storewait=%.0f"
                      % (times[0] / (times[6] or 1), times[1] / (times[6] or 1),
                         times[3] / times[7], times[4] / times[7],
                         times[18] / times[7], times[19] / times[7]))
        ext.prefill_stop_worker()
        ext.free_device(control_ptr)
        ext.free_device(request_ptr)

    print(
        f"\npersistent kernel bandwidth (layer {args.layer}, payload "
        f"{PAYLOAD_BYTES}B/page, mode={args.copy_mode}, "
        f"TMA={'off' if args.no_tma else 'on'}, "
        f"prefill GPU {args.prefill_device} -> decode GPU {args.decode_device})"
    )
    header = (
        f"{'mode':>18} {'reqs':>5} {'pages':>6} {'MB/round':>9} "
        f"{'gpu_ms p50':>11} {'gpu_ms min':>11} {'GB/s mean':>10} {'GB/s best':>10}"
    )
    print(header)
    for result in results:
        if result["mode"].startswith("single:"):
            continue
        print(
            f"{result['mode']:>18} {result['requests']:>5} {result['pages']:>6} "
            f"{result['bytes_per_round'] / 1e6:>9.2f} "
            f"{result['gpu_ms_p50']:>11.3f} {result['gpu_ms_min']:>11.3f} "
            f"{result['bandwidth_gbs_mean']:>10.2f} {result['bandwidth_gbs_best']:>10.2f}"
        )
    verified = [r for r in results if r.get("verified_pages")]
    if verified:
        print(f"verified pages (byte-exact): {verified[0]['verified_pages']}")
    json.dump(
        results,
        open(
            f"/tmp/ukv_peer_fetch_bw_layer{args.layer}_mode{args.copy_mode}"
            f"{'_notma' if args.no_tma else ''}.json",
            "w",
        ),
        indent=1,
    )


if __name__ == "__main__":
    main()
