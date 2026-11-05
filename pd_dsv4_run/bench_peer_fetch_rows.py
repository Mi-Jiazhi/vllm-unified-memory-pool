#!/usr/bin/env python
"""Compare the peer-fetch copy engines on recorded DeepSeek V4 selections.

Replays decode steps captured with UNIFIED_KV_MISS_RECORD_DIR (per layer and
query row: the top-k token indices and which of them are remote) through the
producer-side persistent copy engine, once per engine configuration:

  mode6          every miss page whole (copy_mode 6)
  mode9-page     the K most-selected miss pages of each request whole, the
                 others' selected rows only, page-addressed staging
  mode9-token    the same rows, token-addressed staging

Like bench_peer_fetch_bandwidth.py it collapses the decode worker, the MPS
copy-engine child and the producer into one process over two GPUs: the
engine still reads the packed KV through one GPU's SMs and writes the peer's
staging arena over the same P2P path. Reported per configuration: the bytes
the round moves, its time from publish to completion, and that bandwidth.
With --verify, every remote selection of the untimed first pass is checked
byte for byte: the value and scale rows the decode-side map points it at
must equal its source row in the packed KV. With --conserve the producer runs
as production does by default: pool conservation on, so the persistent kernel
carries the writeback worker as one more CTA after the fetch CTAs (idle here:
it polls its descriptors in decode memory and is never given work).

Usage:
    .venv/bin/python pd_dsv4_run/bench_peer_fetch_rows.py \
        --record /dockerdata/perf_sweep/dsv4pro/runs/ukv_miss/miss_record/rank0
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

PAGE_ROWS = 16
VALUE_BYTES = 576
SCALE_BYTES = 8
ROW_BYTES = VALUE_BYTES + SCALE_BYTES
PAYLOAD_BYTES = PAGE_ROWS * ROW_BYTES
SLOT_BYTES = 9792
SLOT_WAIT_ITERS = 20_000_000
COMPLETION_WAIT_ITERS = 200_000_000
ROW_ENGINE = dict(
    row_page_rows=PAGE_ROWS, row_value_bytes=VALUE_BYTES, row_scale_bytes=SCALE_BYTES
)
# vllm/v1/unified_kv/config.py defaults.
WRITEBACK_DESCRIPTOR_SLOTS = 24
WRITEBACK_ENTRIES_PER_DESC = 300


def load_rounds(record: str, steps: int, layers: list[int]):
    """(topk int32 [rows, k], remote bool [rows, k], seq_lens) per round."""
    with open(os.path.join(record, "meta.json")) as handle:
        meta = json.load(handle)
    topk = np.load(os.path.join(record, "topk.npy"), mmap_mode="r")
    remote = np.load(os.path.join(record, "remote.npy"), mmap_mode="r")
    picked = np.linspace(0, len(meta["steps"]) - 1, steps).astype(int)
    rounds = []
    for s in picked:
        rows = int(meta["steps"][s]["rows"])
        for layer in layers:
            rounds.append(
                (
                    np.ascontiguousarray(topk[s, layer, :rows]),
                    np.ascontiguousarray(remote[s, layer, :rows]).astype(bool),
                    meta["steps"][s]["seq_lens"][:rows],
                )
            )
    return rounds


def verify_round(
    ext, packed, staging, topk, remote, plan, pages_per_request, masks, rows
):
    """Byte-compare every remote selection's staged rows against its source.

    ``packed`` is a decode-device copy of the producer's pool: the producer
    device runs the resident engine, which would block work queued there.
    Returns the number of selections checked; raises on the first mismatch.
    """
    decode = topk.device
    num_requests = topk.shape[0]
    offsets, page_ids = plan
    indices, counts = ext.map_staging_token_indices(
        topk,
        remote,
        None,
        torch.arange(num_requests, dtype=torch.int32, device=decode),
        offsets,
        page_ids,
        PAGE_ROWS,
        0,
        0,
        row_masks=masks,
        staging_rows=rows,
    )
    keep = remote & (topk >= 0)
    # The map compacts each row's remote selections left, in selection order.
    assert torch.equal(counts.to(torch.int64), keep.sum(dim=1)), "map counts"
    columns = torch.arange(topk.shape[1], device=decode).expand_as(topk)
    mapped = indices[columns < counts.unsqueeze(1)].to(torch.int64)
    request = torch.arange(num_requests, device=decode).unsqueeze(1).expand_as(topk)
    token = topk[keep].to(torch.int64)
    block = request[keep] * pages_per_request + token // PAGE_ROWS
    row = token % PAGE_ROWS

    def rows_of(buffer, slots, rows):
        frames = buffer.view(-1, SLOT_BYTES)
        values = frames[:, : PAGE_ROWS * VALUE_BYTES].view(-1, PAGE_ROWS, VALUE_BYTES)
        scales = frames[:, PAGE_ROWS * VALUE_BYTES : PAYLOAD_BYTES].view(
            -1, PAGE_ROWS, SCALE_BYTES
        )
        return values[slots, rows], scales[slots, rows]

    src = rows_of(packed, block, row)
    dst = rows_of(staging, mapped // PAGE_ROWS, mapped % PAGE_ROWS)
    for name, s, d in zip(("value", "scale"), src, dst):
        bad = (s != d).any(dim=1).nonzero()
        if bad.numel():
            i = int(bad[0])
            raise AssertionError(
                f"{int(bad.numel())} of {len(token)} selections differ in the "
                f"{name} row; first: request {int(request[keep][i])} token "
                f"{int(token[i])} -> staged row {int(mapped[i])}"
            )
    return len(token)


def publish_only(ext, inputs, num_requests, args) -> None:
    """GPU time of the decode-side plan build per round (no producer): the
    kernels build_and_publish_plan launches, by name, per configuration."""
    from torch.profiler import ProfilerActivity, profile

    decode = inputs[0][0].device
    max_pages = num_requests * 1024
    token_to_request = torch.arange(num_requests, dtype=torch.int32, device=decode)
    ids = torch.arange(1, num_requests + 1, dtype=torch.int64, device=decode)
    masks = torch.zeros(max_pages, dtype=torch.int64, device=decode)
    whole = torch.zeros(max_pages, dtype=torch.uint8, device=decode)
    first_rows = torch.zeros(max_pages, dtype=torch.int32, device=decode)
    for config in args.configs.split(","):
        mask_args = {}
        if config != "mode6":
            mask_args = dict(
                row_masks_out=masks,
                full_pages_per_request=args.full_pages,
                whole_pages_out=whole,
            )
            if config == "mode9-token":
                mask_args.update(
                    staging_rows_out=first_rows,
                    max_staging_rows=max_pages * PAGE_ROWS,
                )

        def run(mask_args=mask_args):
            for topk, remote in inputs:
                ext.build_and_publish_plan(
                    topk,
                    remote,
                    None,
                    token_to_request,
                    ids,
                    num_requests,
                    PAGE_ROWS,
                    1,
                    0,
                    **mask_args,
                )

        run()
        torch.cuda.synchronize(decode)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.repeats):
                run()
            torch.cuda.synchronize(decode)
        calls = args.repeats * len(inputs)
        kernels = {
            e.key: e.device_time_total / calls
            for e in prof.key_averages()
            if e.device_time_total > 0 and "Memset" not in e.key
        }
        print(
            f"{config:>12}: {sum(kernels.values()):6.1f} us per round  "
            + "  ".join(
                f"{k.split('(')[0]} {v:.1f}"
                for k, v in sorted(kernels.items(), key=lambda kv: -kv[1])
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--layers", default="0,7,14")
    parser.add_argument(
        "--full-pages",
        type=int,
        default=4,
        help="K: whole miss pages per request (copy_mode 9)",
    )
    parser.add_argument(
        "--merge",
        type=int,
        default=1,
        help="recorded rounds per fetch round (their requests side by side), "
        "to measure copy throughput rather than per-round latency",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prefill-device", type=int, default=0)
    parser.add_argument("--decode-device", type=int, default=4)
    parser.add_argument("--ctas", type=int, default=3)
    parser.add_argument("--configs", default="mode6,mode9-page,mode9-token")
    parser.add_argument(
        "--row-engine",
        choices=("production", "candidate"),
        default="production",
        help="copy_mode 9 row engine (candidate: ukv_copy_candidate_rows.cuh)",
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--conserve",
        action="store_true",
        help="pool conservation with an idle writeback worker (production's "
        "default): one more CTA after the fetch CTAs",
    )
    parser.add_argument(
        "--publish-only",
        action="store_true",
        help="time the decode-side plan build only (no producer engine)",
    )
    parser.add_argument(
        "--requests", type=int, default=0, help="first N recorded requests (0: all)"
    )
    args = parser.parse_args()

    import unified_kv_peer_fetch as ext

    rounds = load_rounds(
        args.record, args.steps, [int(v) for v in args.layers.split(",")]
    )
    if args.requests > 0:
        rounds = [
            (t[: args.requests], r[: args.requests], n[: args.requests])
            for t, r, n in rounds
        ]
    if args.merge > 1:
        rounds = [
            (
                np.concatenate([r[0] for r in group]),
                np.concatenate([r[1] for r in group]),
                [n for r in group for n in r[2]],
            )
            for group in zip(*[iter(rounds)] * args.merge)
        ]
    num_requests = rounds[0][0].shape[0]
    # Compressed tokens (compress ratio 4) of the longest request, in pages.
    pages_per_request = max(
        -(-int(max(seq_lens)) // (4 * PAGE_ROWS)) for _, _, seq_lens in rounds
    )
    assert all(int(t.max()) < pages_per_request * PAGE_ROWS for t, _, _ in rounds)
    prefill = torch.device(f"cuda:{args.prefill_device}")
    decode = torch.device(f"cuda:{args.decode_device}")
    if args.publish_only:
        with torch.cuda.device(decode):
            publish_only(
                ext,
                [
                    (torch.from_numpy(t).to(decode), torch.from_numpy(r).to(decode))
                    for t, r, _ in rounds
                ],
                num_requests,
                args,
            )
        return

    # Producer: one layer of packed KV, request i on blocks [i * P, (i+1) * P).
    num_blocks = num_requests * pages_per_request
    packed = torch.randint(
        0, 256, (num_blocks * SLOT_BYTES,), dtype=torch.uint8, device=prefill
    )
    reference = packed.to(decode) if args.verify else None
    torch.cuda.synchronize(prefill)
    torch.cuda.synchronize(decode)

    max_pages = num_requests * 1024
    with torch.cuda.device(decode):
        control_ptr = int(
            ext.alloc_device(int(ext.control_bytes()), args.decode_device)
        )
        request_ptr = int(
            ext.alloc_device(int(ext.request_bytes()), args.decode_device)
        )
        staging = torch.zeros(max_pages * SLOT_BYTES, dtype=torch.uint8, device=decode)
        masks = torch.zeros(max_pages, dtype=torch.int64, device=decode)
        whole = torch.zeros(max_pages, dtype=torch.uint8, device=decode)
        first_rows = torch.zeros(max_pages, dtype=torch.int32, device=decode)
        token_to_request = torch.arange(num_requests, dtype=torch.int32, device=decode)
        ids = torch.arange(1, num_requests + 1, dtype=torch.int64, device=decode)
        inputs = [
            (torch.from_numpy(t).to(decode), torch.from_numpy(r).to(decode))
            for t, r, _ in rounds
        ]
        conserve = {}
        if args.conserve:
            descriptors = torch.zeros(
                WRITEBACK_DESCRIPTOR_SLOTS * int(ext.writeback_descriptor_bytes()),
                dtype=torch.uint8,
                device=decode,
            )
            scratch = torch.zeros(SLOT_BYTES, dtype=torch.uint8, device=decode)
            conserve = dict(
                conserve_pool=True,
                writeback_descriptor_ptr=int(descriptors.data_ptr()),
                writeback_descriptor_bytes=descriptors.numel(),
                writeback_descriptor_slots=WRITEBACK_DESCRIPTOR_SLOTS,
                writeback_entries_per_descriptor=WRITEBACK_ENTRIES_PER_DESC,
                writeback_scratch_ptr=int(scratch.data_ptr()),
                writeback_scratch_bytes=scratch.numel(),
            )

    seq = [0]
    results = []
    for config in args.configs.split(","):
        copy_mode = 6 if config == "mode6" else 9
        token_rows = config == "mode9-token"
        ext.prefill_start_worker(
            args.prefill_device,
            args.decode_device,
            control_ptr,
            request_ptr,
            int(staging.data_ptr()),
            staging.numel(),
            int(packed.data_ptr()),
            packed.numel(),
            [0],
            SLOT_BYTES,
            PAYLOAD_BYTES,
            SLOT_BYTES,
            num_requests,
            pages_per_request,
            True,
            copy_mode,
            args.ctas,
            128,
            **conserve,
            **(
                dict(
                    ROW_ENGINE,
                    staging_token_rows=token_rows,
                    **({"row_engine": 1} if args.row_engine == "candidate" else {}),
                )
                if copy_mode == 9
                else {}
            ),
        )
        try:
            for r in range(num_requests):
                rows = torch.arange(
                    r * pages_per_request,
                    (r + 1) * pages_per_request,
                    dtype=torch.int32,
                )
                # Conservation installs one block row per layer (one layer here).
                ext.prefill_install_request(
                    r + 1, rows.unsqueeze(0) if args.conserve else rows
                )
            moved = 0
            pages = 0
            checked = 0
            times = []
            with torch.cuda.device(decode):
                for repeat in range(args.repeats + 1):
                    for topk, remote in inputs:
                        seq[0] += 1
                        mask_args = {}
                        if copy_mode == 9:
                            mask_args = dict(
                                row_masks_out=masks,
                                full_pages_per_request=args.full_pages,
                                whole_pages_out=whole,
                            )
                            if token_rows:
                                mask_args.update(
                                    staging_rows_out=first_rows,
                                    max_staging_rows=max_pages * PAGE_ROWS,
                                )
                        if repeat == 0 and args.verify:
                            # Stale rows of an earlier round must not pass.
                            staging.fill_(0xA5)
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        offsets, page_ids, total = ext.build_and_publish_plan(
                            topk,
                            remote,
                            None,
                            token_to_request,
                            ids,
                            num_requests,
                            PAGE_ROWS,
                            seq[0],
                            0,
                            control_ptr,
                            request_ptr,
                            SLOT_WAIT_ITERS,
                            0,
                            0,
                            **mask_args,
                        )
                        ext.wait_completion(
                            control_ptr, seq[0], COMPLETION_WAIT_ITERS, 0
                        )
                        end.record()
                        end.synchronize()
                        fault = ext.read_control(control_ptr)[2]
                        if fault:
                            raise RuntimeError(f"{config}: fault {fault}")
                        if repeat == 0:
                            if args.verify:
                                checked += verify_round(
                                    ext,
                                    reference,
                                    staging,
                                    topk,
                                    remote,
                                    (offsets, page_ids),
                                    pages_per_request,
                                    masks if copy_mode == 9 else None,
                                    first_rows if token_rows else None,
                                )
                            continue
                        n = int(total.item())
                        times.append(start.elapsed_time(end))
                        pages += n
                        if copy_mode == 6:
                            moved += n * PAYLOAD_BYTES
                        else:
                            rows = sum(
                                bin(m & 0xFFFF).count("1") for m in masks[:n].tolist()
                            )
                            moved += rows * ROW_BYTES
            if os.environ.get("UKV_DEBUG_TIMING") and copy_mode == 9:
                t = ext.debug_times().tolist()
                claims = max(t[27], 1)
                print(
                    f"{config}: per warp claim {t[25] / claims:.0f} cycles, "
                    f"row stream {t[26] / claims:.0f} cycles, "
                    f"{t[28] / claims:.1f} row steps per claim ({claims} claims)"
                )
        finally:
            ext.prefill_stop_worker()
        if args.verify:
            print(f"{config}: {checked} remote selections staged byte-exact")
        ms = sum(times)
        results.append(
            dict(
                config=config,
                rounds=len(times),
                pages_per_round=pages / len(times),
                mb_per_round=moved / len(times) / 1e6,
                ms_per_round=ms / len(times),
                gbs=moved / (ms * 1e-3) / 1e9,
            )
        )
    base = results[0]
    print(
        f"{num_requests} requests, {len(inputs)} recorded rounds x "
        f"{args.repeats}, K={args.full_pages}, {args.ctas} CTAs"
        + (" + writeback CTA (conserve)" if args.conserve else "")
    )
    print(
        f"{'config':>12} {'pages':>7} {'MB/round':>9} {'ms/round':>9} "
        f"{'GB/s':>7} {'bytes vs 6':>10} {'time vs 6':>9} {'GB/s vs 6':>9}"
    )
    for r in results:
        print(
            f"{r['config']:>12} {r['pages_per_round']:>7.0f} "
            f"{r['mb_per_round']:>9.2f} {r['ms_per_round']:>9.3f} "
            f"{r['gbs']:>7.1f} {r['mb_per_round'] / base['mb_per_round']:>10.3f} "
            f"{r['ms_per_round'] / base['ms_per_round']:>9.3f} "
            f"{r['gbs'] / base['gbs']:>9.3f}"
        )


if __name__ == "__main__":
    main()
