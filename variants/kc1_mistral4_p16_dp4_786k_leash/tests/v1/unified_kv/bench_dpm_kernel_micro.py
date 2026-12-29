#!/usr/bin/env python3
"""Standalone microbenchmark, per-phase ablation, bitwise verifier, and
CUDA-Graph DpmBatchUpdater stress test for `ukv_detect_publish_map_p16_kernel`.

Usage:
  # Baseline benchmark + ablation + save bitwise reference snapshot:
  python bench_dpm_kernel_micro.py --mode all --save-ref /tmp/dpm_ref.pt

  # Verify optimized .so against saved reference + run 5000x Graph replay + bench:
  python bench_dpm_kernel_micro.py --mode all --check-ref /tmp/dpm_ref.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch

FLAG_SKIP_PLAN_OUT = 1 << 0
FLAG_SKIP_TAIL_FILL = 1 << 1
FLAG_SKIP_TB_STATS = 1 << 2
FLAG_FOLLOWER_ONLY = 1 << 3

UKV_MAX_BATCH_REQUESTS = 256
UKV_MAX_MISS_PAGES = 262144
FETCH_REQ_BYTES = 4197504
FETCH_CTL_BYTES = 128

# Exact byte offsets in struct FetchRequest (alignas(128))
OFF_FETCH_SEQ = 0
OFF_LAYER_INDEX = 4
OFF_REQUEST_COUNT = 8
OFF_STAGING_SLOT_BASE = 12
OFF_PREFILL_REQ_IDS = 16
OFF_REQ_PAGE_OFFSETS = 16 + UKV_MAX_BATCH_REQUESTS * 8  # 2064
OFF_LOGICAL_PAGE_IDS = OFF_REQ_PAGE_OFFSETS + (UKV_MAX_BATCH_REQUESTS + 1) * 4  # 3092
OFF_ROW_MASKS = ((OFF_LOGICAL_PAGE_IDS + UKV_MAX_MISS_PAGES * 4) + 7) & ~7  # 1051672
OFF_STAGING_ROWS = OFF_ROW_MASKS + UKV_MAX_MISS_PAGES * 8  # 3148824


def load_ext(ext_dir: str):
    so_candidates = sorted(Path(ext_dir).glob("unified_kv_peer_fetch*.so"))
    if not so_candidates:
        raise FileNotFoundError(f"No unified_kv_peer_fetch*.so in {ext_dir}")
    so_path = str(so_candidates[0])
    spec = importlib.util.spec_from_file_location("unified_kv_peer_fetch", so_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod, so_path


def make_case(
    *,
    num_requests: int,
    next_n: int,
    active_pages: int,
    local_ratio: float,
    has_tokbuf: bool = True,
    tb_slots: int = 1024,
    tb_hit_frac: float = 0.15,
    tb_policy: int = 0,
    width: int = 2048,
    num_producers: int = 1,
    with_cand_out: bool = True,
    flags: int = FLAG_SKIP_PLAN_OUT | FLAG_SKIP_TAIL_FILL | FLAG_SKIP_TB_STATS,
    seed: int = 12345,
    device: str = "cuda:0",
    empty_miss: bool = False,
    overflow_pages: bool = False,
    partial_valid: bool = False,
):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    num_tokens = num_requests * next_n
    page_stride = max(active_pages, 49152)
    max_pages = active_pages
    num_ctx_tokens = active_pages * 16

    # Build block_table [num_requests, max_pages]:
    # local_ratio fraction >= 0 (local physical blocks), rest = -1 (remote).
    bt_cpu = torch.full((num_requests, max_pages), -1, dtype=torch.int32)
    if empty_miss:
        bt_cpu = torch.arange(max_pages, dtype=torch.int32).unsqueeze(0).expand(num_requests, -1).clone()
    else:
        rand_local = torch.rand((num_requests, max_pages), generator=gen) < local_ratio
        phys_ids = torch.arange(max_pages, dtype=torch.int32).unsqueeze(0).expand(num_requests, -1) + 100
        bt_cpu[rand_local] = phys_ids[rand_local]

    # Build topk_indices [num_tokens, width]: unique-ish sorted/unsorted token ids in [0, num_ctx_tokens)
    # Use realistic clustered + scattered distribution mimicking DSA indexer output.
    topk_cpu = torch.empty((num_tokens, width), dtype=torch.int32)
    for r in range(num_requests):
        # Pick ~250 base pages per request and draw tokens across draft rows with overlap
        base_pages = torch.randint(0, active_pages, (min(active_pages, 384),), generator=gen, dtype=torch.int32)
        for j in range(next_n):
            row = r * next_n + j
            # 60% from shared hot pages (causes realistic multi-token per page & cross-draft overlap),
            # 40% scattered across entire context.
            n_hot = int(width * 0.6)
            n_scat = width - n_hot
            hot_p = base_pages[torch.randint(0, len(base_pages), (n_hot,), generator=gen)]
            hot_t = hot_p * 16 + torch.randint(0, 16, (n_hot,), generator=gen, dtype=torch.int32)
            scat_t = torch.randint(0, num_ctx_tokens, (n_scat,), generator=gen, dtype=torch.int32)
            row_t = torch.cat([hot_t, scat_t], dim=0)
            # Shuffle order like unsorted top-k output
            perm = torch.randperm(width, generator=gen)
            row_t = row_t[perm]
            # Deduplicate within a row by replacing exact duplicates with -1 or distinct tokens
            # (Real topk has distinct tokens per row; fast unique via sort/dedup)
            uniq_t = torch.unique(row_t)
            if len(uniq_t) < width:
                extra = torch.arange(0, width - len(uniq_t), dtype=torch.int32)
                # Ensure unique by mixing with random distinct tokens
                row_t[: len(uniq_t)] = uniq_t
                row_t[len(uniq_t) :] = -1
                row_t = row_t[torch.randperm(width, generator=gen)]
            else:
                row_t = uniq_t[torch.randperm(len(uniq_t), generator=gen)[:width]]
            topk_cpu[row] = row_t

    token_to_req_cpu = torch.arange(num_requests, dtype=torch.int32).repeat_interleave(next_n)
    is_valid_cpu = torch.ones((num_tokens,), dtype=torch.uint8)
    if partial_valid and num_tokens > 1:
        is_valid_cpu[-1] = 0

    # Outputs
    mask_out = torch.full((num_tokens, width), 7, dtype=torch.uint8, device=device)
    global_out = torch.full((num_tokens, width), -7, dtype=torch.int32, device=device)
    len_out = torch.full((num_tokens,), -7, dtype=torch.int32, device=device)
    cand_out = (
        torch.full((num_tokens, width), -9, dtype=torch.int32, device=device)
        if with_cand_out
        else None
    )

    cap_pages = 32 if overflow_pages else 65536
    offsets_out = torch.full((num_requests + 1,), -1, dtype=torch.int32, device=device)
    page_ids_out = torch.full((cap_pages,), -1, dtype=torch.int32, device=device)
    total_out = torch.full((1,), -1, dtype=torch.int32, device=device)
    row_masks_out = torch.full((cap_pages,), -1, dtype=torch.int64, device=device)
    whole_pages_out = torch.full((cap_pages,), 255, dtype=torch.uint8, device=device)
    staging_rows_out = torch.full((cap_pages,), -1, dtype=torch.int32, device=device)
    staging_token_indices = torch.full((num_tokens, width), -7, dtype=torch.int32, device=device)
    staging_token_counts = torch.full((num_tokens,), -7, dtype=torch.int32, device=device)
    prefill_request_ids = (torch.arange(num_requests, dtype=torch.int64) + 10001).to(device)

    # Tokbuf tensors
    tb_kwargs = {}
    if has_tokbuf:
        num_layers = 4
        tb_layer = 2
        tb_tags_cpu = torch.full((num_requests, num_layers, tb_slots), -1, dtype=torch.int32)
        for r in range(num_requests):
            # Populate tb_slots with tb_hit_frac tokens drawn from this req's topk remote tokens
            # and remaining slots with random distinct tokens in [0, num_ctx_tokens)
            req_toks = topk_cpu[r * next_n : (r + 1) * next_n].reshape(-1)
            req_toks = req_toks[req_toks >= 0]
            pages = req_toks >> 4
            is_rem = bt_cpu[r, pages] < 0
            rem_toks = torch.unique(req_toks[is_rem])
            n_hit = min(int(tb_slots * tb_hit_frac), len(rem_toks))
            chosen_hits = rem_toks[:n_hit] if n_hit > 0 else torch.empty((0,), dtype=torch.int32)
            # Fill rest with distinct random tokens (realistic full 1024-slot table with
            # strictly unique tags matching the real tokbuf invariant)
            hit_set = set(chosen_hits.tolist())
            fill_list = []
            while len(fill_list) < tb_slots - n_hit:
                cand = torch.randint(0, num_ctx_tokens, ((tb_slots - n_hit) * 2,), generator=gen, dtype=torch.int32).tolist()
                for v in cand:
                    if v not in hit_set:
                        hit_set.add(v)
                        fill_list.append(v)
                        if len(fill_list) == tb_slots - n_hit:
                            break
            filler = torch.tensor(fill_list, dtype=torch.int32)
            all_tags = torch.cat([chosen_hits, filler], dim=0)[:tb_slots]
            tb_tags_cpu[r, tb_layer] = all_tags[torch.randperm(tb_slots, generator=gen)]

        tb_last_init = torch.randint(1, 500, (num_requests, num_layers, tb_slots), generator=gen, dtype=torch.int32)
        tb_score_init = torch.rand((num_requests, num_layers, tb_slots), generator=gen, dtype=torch.float32) * 5.0
        blocks_per_id = tb_slots // 16
        tb_blocks = (
            torch.arange(num_requests * blocks_per_id, dtype=torch.int32).reshape(num_requests, blocks_per_id)
            + 50000
        ).to(device)
        tb_row_ids = torch.arange(num_requests, dtype=torch.int32, device=device)
        tb_seq_lens = torch.full((num_requests,), 1000, dtype=torch.int32, device=device)
        tb_stats = torch.zeros((num_layers, 8), dtype=torch.int64, device=device)
        tb_kwargs = dict(
            tb_tags=tb_tags_cpu.to(device),
            tb_last=tb_last_init.to(device),
            tb_score=tb_score_init.to(device),
            tb_blocks=tb_blocks,
            tb_row_ids=tb_row_ids,
            tb_seq_lens=tb_seq_lens,
            tb_stats=tb_stats,
            tb_layer=tb_layer,
            tb_policy=tb_policy,
            tb_log2_decay=-0.01,
        )

    # Wire buffers
    req_bufs = [torch.zeros((FETCH_REQ_BYTES,), dtype=torch.uint8, device=device) for _ in range(num_producers)]
    ctl_bufs = [torch.zeros((FETCH_CTL_BYTES,), dtype=torch.uint8, device=device) for _ in range(num_producers)]
    req_producer_slots = (
        torch.arange(num_requests, dtype=torch.int32, device=device) % num_producers
        if num_producers > 1
        else None
    )

    return dict(
        topk_indices=topk_cpu.to(device),
        block_table=bt_cpu.to(device),
        token_to_req=token_to_req_cpu.to(device),
        is_valid=is_valid_cpu.to(device),
        mask_out=mask_out,
        global_out=global_out,
        len_out=len_out,
        cand_out=cand_out,
        storage_block_size=16,
        page_stride=page_stride,
        active_pages=active_pages,
        offsets_out=offsets_out,
        page_ids_out=page_ids_out,
        total_out=total_out,
        row_masks_out=row_masks_out,
        full_pages_per_request=0,
        whole_pages_out=whole_pages_out,
        staging_rows_out=staging_rows_out,
        max_staging_rows=1024 if overflow_pages else 65536 * 16,
        prefill_request_ids=prefill_request_ids,
        num_requests=num_requests,
        fetch_seq=77,
        layer_index=3,
        staging_slot_base=128,
        slot_wait_iters=100000,
        debug_ptr=0,
        max_miss_pages=cap_pages,
        staging_token_indices=staging_token_indices,
        staging_token_counts=staging_token_counts,
        flags=flags,
        tb_kwargs=tb_kwargs,
        req_bufs=req_bufs,
        ctl_bufs=ctl_bufs,
        num_producers=num_producers,
        req_producer_slots=req_producer_slots,
    )


def invoke_dpm(ext, c: dict, fetch_seq_override: int | None = None):
    fseq = c["fetch_seq"] if fetch_seq_override is None else fetch_seq_override
    multi_kwargs = {}
    if c["num_producers"] > 1:
        multi_kwargs = dict(
            req_producer_slots=c["req_producer_slots"],
            multi_control_ptrs=[b.data_ptr() for b in c["ctl_bufs"]],
            multi_request_ptrs=[b.data_ptr() for b in c["req_bufs"]],
            multi_fetch_seqs=[fseq + p for p in range(c["num_producers"])],
        )
        control_ptr = c["ctl_bufs"][0].data_ptr()
        request_ptr = c["req_bufs"][0].data_ptr()
    else:
        control_ptr = c["ctl_bufs"][0].data_ptr()
        request_ptr = c["req_bufs"][0].data_ptr()

    ext.detect_publish_map(
        c["topk_indices"],
        c["block_table"],
        c["token_to_req"],
        c["is_valid"],
        c["mask_out"],
        c["global_out"],
        c["len_out"],
        c["storage_block_size"],
        c["page_stride"],
        c["active_pages"],
        c["offsets_out"],
        c["page_ids_out"],
        c["total_out"],
        c["row_masks_out"],
        c["full_pages_per_request"],
        c["whole_pages_out"],
        c["staging_rows_out"],
        c["max_staging_rows"],
        c["prefill_request_ids"],
        c["num_requests"],
        fseq,
        c["layer_index"],
        c["staging_slot_base"],
        control_ptr,
        request_ptr,
        c["slot_wait_iters"],
        c["debug_ptr"],
        c["max_miss_pages"],
        c["staging_token_indices"],
        c["staging_token_counts"],
        cand_out=c["cand_out"],
        flags=c["flags"],
        **c["tb_kwargs"],
        **multi_kwargs,
    )


def extract_outputs(c: dict) -> dict:
    """Snapshot all semantically significant outputs for 0-bit bitwise comparison."""
    torch.cuda.synchronize()
    mask_u8 = c["mask_out"].cpu()
    len_out = c["len_out"].cpu()
    rem_cnt = c["staging_token_counts"].cpu()
    global_out = c["global_out"].cpu()
    rem_idx = c["staging_token_indices"].cpu()
    skip_tail = (c["flags"] & FLAG_SKIP_TAIL_FILL) != 0
    skip_plan = (c["flags"] & FLAG_SKIP_PLAN_OUT) != 0

    # Mask tail elements past len_out / rem_cnt when skip_tail is enabled
    if skip_tail:
        g_clean = torch.full_like(global_out, -1)
        r_clean = torch.full_like(rem_idx, -1)
        for row in range(len_out.numel()):
            gl = int(len_out[row].item())
            rl = int(rem_cnt[row].item())
            if gl > 0:
                g_clean[row, :gl] = global_out[row, :gl]
            if rl > 0:
                r_clean[row, :rl] = rem_idx[row, :rl]
    else:
        g_clean = global_out
        r_clean = rem_idx

    # For cand_out, tokbuf_fill ONLY reads positions where mask_out != 0
    cand_remote = None
    if c["cand_out"] is not None:
        cand_cpu = c["cand_out"].cpu()
        cand_remote = torch.where(mask_u8 != 0, cand_cpu, torch.tensor(-1, dtype=torch.int32))

    # Extract wire FetchRequest + FetchControl for each producer
    wire = []
    for p in range(c["num_producers"]):
        rb = c["req_bufs"][p].cpu().numpy().tobytes()
        cb = c["ctl_bufs"][p].cpu().numpy().tobytes()
        fseq, lid, rcnt, sbase = struct.unpack_from("<4I", rb, 0)
        req_ready, comp_seq, fcode, fdet = struct.unpack_from("<2I2i", cb, 0)
        preq_ids = struct.unpack_from(f"<{rcnt}Q", rb, OFF_PREFILL_REQ_IDS) if rcnt > 0 else ()
        poffs = struct.unpack_from(f"<{rcnt + 1}I", rb, OFF_REQ_PAGE_OFFSETS) if rcnt > 0 else ()
        tot_pages = poffs[-1] if poffs else 0
        pids = struct.unpack_from(f"<{tot_pages}I", rb, OFF_LOGICAL_PAGE_IDS) if tot_pages > 0 else ()
        rmasks = struct.unpack_from(f"<{tot_pages}Q", rb, OFF_ROW_MASKS) if tot_pages > 0 else ()
        srows = struct.unpack_from(f"<{tot_pages}I", rb, OFF_STAGING_ROWS) if tot_pages > 0 else ()
        wire.append(
            dict(
                header=(fseq, lid, rcnt, sbase),
                ctl=(req_ready, comp_seq, fcode, fdet),
                preq_ids=torch.tensor(preq_ids, dtype=torch.int64),
                poffs=torch.tensor(poffs, dtype=torch.int64),
                pids=torch.tensor(pids, dtype=torch.int64),
                rmasks=torch.tensor(rmasks, dtype=torch.int64),
                srows=torch.tensor(srows, dtype=torch.int64),
            )
        )

    out = dict(
        mask_out=mask_u8,
        len_out=len_out,
        rem_cnt=rem_cnt,
        global_out=g_clean,
        rem_idx=r_clean,
        cand_remote=cand_remote,
        wire=wire,
    )
    if not skip_plan:
        tot = int(c["total_out"].cpu().item())
        out["offsets_out"] = c["offsets_out"].cpu()
        out["total_out"] = tot
        out["page_ids_out"] = c["page_ids_out"][: max(tot, 0)].cpu()
        out["row_masks_out"] = c["row_masks_out"][: max(tot, 0)].cpu()
        out["whole_pages_out"] = c["whole_pages_out"][: max(tot, 0)].cpu()
        out["staging_rows_out"] = c["staging_rows_out"][: max(tot, 0)].cpu()
    if c["tb_kwargs"]:
        out["tb_last"] = c["tb_kwargs"]["tb_last"].cpu()
        out["tb_score"] = c["tb_kwargs"]["tb_score"].cpu()
        if (c["flags"] & FLAG_SKIP_TB_STATS) == 0:
            out["tb_stats"] = c["tb_kwargs"]["tb_stats"].cpu()
    return out


def compare_outputs(name: str, ref: dict, got: dict) -> None:
    for k in ("mask_out", "len_out", "rem_cnt", "global_out", "rem_idx", "cand_remote"):
        rv, gv = ref[k], got[k]
        if rv is None and gv is None:
            continue
        if not torch.equal(rv, gv):
            diff = (rv != gv).nonzero(as_tuple=False)
            idx0 = tuple(diff[0].tolist())
            raise AssertionError(
                f"[{name}] MISMATCH in {k}: {diff.shape[0]} diffs, first at {idx0}: "
                f"ref={rv[idx0].item()} got={gv[idx0].item()}"
            )
    for k in ("offsets_out", "page_ids_out", "row_masks_out", "whole_pages_out", "staging_rows_out", "tb_last", "tb_stats"):
        if k in ref:
            if not torch.equal(ref[k], got[k]):
                raise AssertionError(f"[{name}] MISMATCH in {k}")
    if "total_out" in ref and ref["total_out"] != got["total_out"]:
        raise AssertionError(f"[{name}] MISMATCH in total_out: ref={ref['total_out']} got={got['total_out']}")
    if "tb_score" in ref:
        if not torch.equal(ref["tb_score"], got["tb_score"]):
            max_diff = (ref["tb_score"] - got["tb_score"]).abs().max().item()
            raise AssertionError(f"[{name}] MISMATCH in tb_score: max_diff={max_diff}")
    assert len(ref["wire"]) == len(got["wire"])
    for p, (rw, gw) in enumerate(zip(ref["wire"], got["wire"])):
        if rw["header"] != gw["header"]:
            raise AssertionError(f"[{name}] wire[{p}] header mismatch: ref={rw['header']} got={gw['header']}")
        if rw["ctl"] != gw["ctl"]:
            raise AssertionError(f"[{name}] wire[{p}] ctl mismatch: ref={rw['ctl']} got={gw['ctl']}")
        for wk in ("preq_ids", "poffs", "pids", "rmasks", "srows"):
            if not torch.equal(rw[wk], gw[wk]):
                raise AssertionError(f"[{name}] wire[{p}].{wk} mismatch")


def build_bitwise_suite() -> list[tuple[str, dict]]:
    cases = []
    # Core matrix: num_requests x next_n x active_pages x local_ratio
    for nr in (1, 2, 4, 8):
        for nn in (1, 2, 4):
            ap = 32768 if nr <= 4 else 16384
            for lr in (0.12, 0.40):
                cases.append((
                    f"nr{nr}_nn{nn}_ap{ap}_r{int(lr*100)}",
                    dict(num_requests=nr, next_n=nn, active_pages=ap, local_ratio=lr, has_tokbuf=True, num_producers=1),
                ))
    # Active pages corners (8K, 16K, 32K, 49K) + next_n=3 + no tokbuf + LRFU + multi-producer + full plan/tail/stats
    cases.extend([
        ("ap8192_nn4_nr2", dict(num_requests=2, next_n=4, active_pages=8192, local_ratio=0.12, has_tokbuf=True)),
        ("ap49152_nn4_nr2", dict(num_requests=2, next_n=4, active_pages=49152, local_ratio=0.12, has_tokbuf=True)),
        ("nn3_nr2_tb", dict(num_requests=2, next_n=3, active_pages=16384, local_ratio=0.12, has_tokbuf=True)),
        ("notb_nn4_nr1", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=False, with_cand_out=False)),
        ("notb_nn4_nr2", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=False, with_cand_out=False)),
        ("lrfu_nn4_nr1", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, tb_policy=1)),
        ("lrfu_nn4_nr2", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, tb_policy=1)),
        ("multiprod4_nr1", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, num_producers=4)),
        ("multiprod4_nr4", dict(num_requests=4, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, num_producers=4)),
        ("follower_nr1", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, flags=FLAG_SKIP_PLAN_OUT | FLAG_SKIP_TAIL_FILL | FLAG_SKIP_TB_STATS | FLAG_FOLLOWER_ONLY)),
        ("follower_mp4_nr4", dict(num_requests=4, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, num_producers=4, flags=FLAG_SKIP_PLAN_OUT | FLAG_SKIP_TAIL_FILL | FLAG_SKIP_TB_STATS | FLAG_FOLLOWER_ONLY)),
        ("flags0_fullout_nr1", dict(num_requests=1, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, flags=0)),
        ("flags0_fullout_nr2", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, flags=0)),
        ("flags0_fullout_nn1_nr1", dict(num_requests=1, next_n=1, active_pages=16384, local_ratio=0.12, has_tokbuf=True, flags=0)),
        ("empty_miss_nr1", dict(num_requests=1, next_n=4, active_pages=16384, local_ratio=1.0, has_tokbuf=True, empty_miss=True)),
        ("empty_miss_nr2", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=1.0, has_tokbuf=True, empty_miss=True)),
        ("overflow_nr1", dict(num_requests=1, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, overflow_pages=True)),
        ("overflow_nr2", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, overflow_pages=True)),
        ("partial_valid_nr1", dict(num_requests=1, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, partial_valid=True)),
        ("partial_valid_nr2", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, partial_valid=True)),
        ("width1024_nr2", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, width=1024, flags=0)),
        ("width1536_nr1", dict(num_requests=1, next_n=4, active_pages=16384, local_ratio=0.12, has_tokbuf=True, width=1536, flags=0)),
    ])
    return cases


def bench_graph_us(ext, c: dict, warmup: int = 50, iters: int = 500, n_unroll: int = 10) -> float:
    """Measure average per-kernel execution time in microseconds using a captured CUDA Graph."""
    # Warmup eager (populates cooperative occupancy cache and opt-in SMEM attr)
    for _ in range(3):
        for cb in c["ctl_bufs"]:
            cb.zero_()
        invoke_dpm(ext, c)
    torch.cuda.synchronize()

    is_follower = (c["flags"] & FLAG_FOLLOWER_ONLY) != 0
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n_unroll):
            if not is_follower:
                for cb in c["ctl_bufs"]:
                    cb.zero_()
            invoke_dpm(ext, c)
    torch.cuda.synchronize()

    # Measure overhead of zero_ alone when publish=True so we can report pure kernel time
    zero_us = 0.0
    if not is_follower:
        gz = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gz):
            for _ in range(n_unroll):
                for cb in c["ctl_bufs"]:
                    cb.zero_()
        torch.cuda.synchronize()
        for _ in range(warmup):
            gz.replay()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            gz.replay()
        e1.record()
        torch.cuda.synchronize()
        zero_us = (e0.elapsed_time(e1) * 1000.0) / (iters * n_unroll)

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    total_us = (e0.elapsed_time(e1) * 1000.0) / (iters * n_unroll)
    return max(0.0, total_us - zero_us)


def run_fsg_replay_test(ext, num_requests: int, next_n: int, num_layers: int = 8, replays: int = 5000):
    """Capture a multi-layer CUDA Graph, build DpmBatchUpdater, hot-update and replay `replays` times."""
    cases = [
        make_case(
            num_requests=num_requests,
            next_n=next_n,
            active_pages=32768,
            local_ratio=0.12,
            has_tokbuf=True,
            num_producers=1,
            seed=100 + lid,
        )
        for lid in range(num_layers)
    ]
    for lid, c in enumerate(cases):
        c["layer_index"] = lid
        c["fetch_seq"] = 10 + lid

    # Warmup
    for c in cases:
        c["ctl_bufs"][0].zero_()
        invoke_dpm(ext, c)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        for c in cases:
            c["ctl_bufs"][0].zero_()
            invoke_dpm(ext, c)
    g.instantiate()
    torch.cuda.synchronize()

    raw_graph = g.raw_cuda_graph()
    raw_exec = g.raw_cuda_graph_exec()
    updater = ext.DpmBatchUpdater(raw_graph, list(range(num_layers)))
    assert updater.num_nodes() == num_layers, f"Expected {num_layers} DPM nodes, got {updater.num_nodes()}"

    t0 = time.perf_counter()
    for step in range(replays):
        fseqs = [1000 + step * num_layers + lid for lid in range(num_layers)]
        sbases = [(step + lid) % 2 * 128 for lid in range(num_layers)]
        updater.update(
            raw_exec,
            fseqs,
            sbases,
            [c["max_miss_pages"] for c in cases],
            [c["page_ids_out"].numel() for c in cases],
            [c["row_masks_out"].data_ptr() for c in cases],
            [c["whole_pages_out"].data_ptr() for c in cases],
            [c["row_masks_out"].numel() for c in cases],
            [c["staging_rows_out"].data_ptr() for c in cases],
            [c["max_staging_rows"] for c in cases],
        )
        g.replay()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    # Verify final step's updated fetch_seq & staging_slot_base landed in FetchRequest headers!
    last_step = replays - 1
    for lid, c in enumerate(cases):
        rb = c["req_bufs"][0].cpu().numpy().tobytes()
        fseq, flid, rcnt, sbase = struct.unpack_from("<4I", rb, 0)
        exp_fseq = 1000 + last_step * num_layers + lid
        exp_sbase = (last_step + lid) % 2 * 128
        assert fseq == exp_fseq, f"layer {lid}: fetch_seq={fseq} != {exp_fseq}"
        assert flid == lid, f"layer {lid}: layer_index={flid} != {lid}"
        assert rcnt == num_requests, f"layer {lid}: request_count={rcnt} != {num_requests}"
        assert sbase == exp_sbase, f"layer {lid}: staging_slot_base={sbase} != {exp_sbase}"
    print(
        f"  [FSG PASS] nr={num_requests} nn={next_n} layers={num_layers} "
        f"replays={replays} in {dt:.2f}s ({dt / replays * 1e6:.1f} us/step)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ext-dir",
        default="/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext",
    )
    ap.add_argument("--mode", default="all", choices=["all", "bench", "ablate", "bitwise", "fsg"])
    ap.add_argument("--save-ref", default="")
    ap.add_argument("--check-ref", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    ext, so_path = load_ext(args.ext_dir)
    dev_name = torch.cuda.get_device_name(0)
    print(f"Loaded {so_path} on {dev_name}", flush=True)
    report: dict = {"so_path": so_path, "device": dev_name, "bench": {}, "ablation": {}}

    # 1. Bitwise save / check
    if args.mode in ("all", "bitwise"):
        suite = build_bitwise_suite()
        if args.save_ref:
            snaps = {}
            for name, kw in suite:
                c = make_case(**kw)
                invoke_dpm(ext, c)
                snaps[name] = extract_outputs(c)
            torch.save(snaps, args.save_ref)
            print(f"[BITWISE] Saved {len(snaps)} reference cases -> {args.save_ref}", flush=True)
        if args.check_ref:
            ref_snaps = torch.load(args.check_ref, weights_only=False)
            for name, kw in suite:
                c = make_case(**kw)
                invoke_dpm(ext, c)
                got = extract_outputs(c)
                compare_outputs(name, ref_snaps[name], got)
            print(f"[BITWISE PASS] All {len(suite)} cases matched 0-bit identical!", flush=True)

    # 2. Full-Step CUDA Graph + DpmBatchUpdater stress test
    if args.mode in ("all", "fsg"):
        print("\n=== Full-Step CUDA Graph + DpmBatchUpdater 5000x Replay ===", flush=True)
        for nr, nn in ((1, 4), (2, 4), (4, 4), (1, 2), (2, 2), (1, 1)):
            run_fsg_replay_test(ext, nr, nn, num_layers=8, replays=5000)

    # 3. Core benchmark matrix
    if args.mode in ("all", "bench"):
        print("\n=== Core DPM Latency Matrix (us/kernel, CUDA Graph replay) ===", flush=True)
        print(f"{'case':36s} | {'pub_us':>8s} | {'fol_us':>8s} | {'72L_ms':>7s}", flush=True)
        print("-" * 68, flush=True)
        bench_specs = [
            ("nr1_nn4_ap32k_r12_tb (bs=2 M4)", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12)),
            ("nr2_nn4_ap32k_r12_tb (bs=4 M4)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12)),
            ("nr4_nn4_ap32k_r12_tb (bs=8 M4)", dict(num_requests=4, next_n=4, active_pages=32768, local_ratio=0.12)),
            ("nr8_nn4_ap32k_r12_tb (bs=16 M4)", dict(num_requests=8, next_n=4, active_pages=32768, local_ratio=0.12)),
            ("nr1_nn4_ap8k_r12_tb  (128K bs=2)", dict(num_requests=1, next_n=4, active_pages=8192, local_ratio=0.12)),
            ("nr2_nn4_ap8k_r12_tb  (128K bs=4)", dict(num_requests=2, next_n=4, active_pages=8192, local_ratio=0.12)),
            ("nr4_nn4_ap8k_r12_tb  (128K bs=8)", dict(num_requests=4, next_n=4, active_pages=8192, local_ratio=0.12)),
            ("nr2_nn4_ap16k_r12_tb (256K bs=4)", dict(num_requests=2, next_n=4, active_pages=16384, local_ratio=0.12)),
            ("nr2_nn4_ap49k_r12_tb (786K bs=4)", dict(num_requests=2, next_n=4, active_pages=49152, local_ratio=0.12)),
            ("nr2_nn4_ap32k_r40_tb (r=0.40)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.40)),
            ("nr2_nn4_ap32k_r12_mp4 (4-prod)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, num_producers=4)),
            ("nr1_nn2_ap32k_r12_tb (MTP1 bs=2)", dict(num_requests=1, next_n=2, active_pages=32768, local_ratio=0.12)),
            ("nr2_nn2_ap32k_r12_tb (MTP1 bs=4)", dict(num_requests=2, next_n=2, active_pages=32768, local_ratio=0.12)),
            ("nr4_nn2_ap32k_r12_tb (MTP1 bs=8)", dict(num_requests=4, next_n=2, active_pages=32768, local_ratio=0.12)),
            ("nr1_nn1_ap32k_r12_tb (no-spec)", dict(num_requests=1, next_n=1, active_pages=32768, local_ratio=0.12)),
            ("nr2_nn1_ap32k_r12_tb (no-spec)", dict(num_requests=2, next_n=1, active_pages=32768, local_ratio=0.12)),
        ]
        for label, kw in bench_specs:
            c_pub = make_case(**kw)
            t_pub = bench_graph_us(ext, c_pub, iters=args.iters)
            c_fol = make_case(**kw, flags=FLAG_SKIP_PLAN_OUT | FLAG_SKIP_TAIL_FILL | FLAG_SKIP_TB_STATS | FLAG_FOLLOWER_ONLY)
            t_fol = bench_graph_us(ext, c_fol, iters=args.iters)
            report["bench"][label] = {"pub_us": round(t_pub, 2), "fol_us": round(t_fol, 2)}
            print(f"{label:36s} | {t_pub:8.2f} | {t_fol:8.2f} | {t_pub * 72 / 1000:7.3f}", flush=True)

    # 4. Component ablation (pinpoints Phase 0 / Phase 1 / tokbuf / cand_out / Phase 2 / Phase 3 costs)
    if args.mode in ("all", "ablate"):
        print("\n=== Phase/Feature Ablation (nr=2, nn=4, ap=32768, r=0.12) ===", flush=True)
        ablate_specs = [
            ("full (tb=1, cand=1, pub=1)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, with_cand_out=True)),
            ("no_cand (tb=1, cand=0, pub=1)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, with_cand_out=False)),
            ("no_tb (tb=0, cand=0, pub=1)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=False, with_cand_out=False)),
            ("all_local (tb=1, r=1.0, 0 miss)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=1.0, has_tokbuf=True, empty_miss=True)),
            ("all_local_notb (tb=0, r=1.0)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=1.0, has_tokbuf=False, with_cand_out=False, empty_miss=True)),
            ("lrfu (tb=1, policy=1)", dict(num_requests=2, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, tb_policy=1)),
            ("nr1_full (tb=1, cand=1, pub=1)", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=True, with_cand_out=True)),
            ("nr1_notb (tb=0, cand=0, pub=1)", dict(num_requests=1, next_n=4, active_pages=32768, local_ratio=0.12, has_tokbuf=False, with_cand_out=False)),
        ]
        for label, kw in ablate_specs:
            c = make_case(**kw)
            us = bench_graph_us(ext, c, iters=args.iters)
            report["ablation"][label] = round(us, 2)
            print(f"  {label:34s}: {us:7.2f} us", flush=True)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"\nSaved JSON report -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
