# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU unit tests for hg20 P1 optimizations:
1. Token-addressed mark+publish+map CUDA graph capture & in-place param update.
2. Side-stream tokbuf_fill (fill_mode='stream') on DSv4 (576+8) layout.
"""

from __future__ import annotations

import pytest
import torch
import unified_kv_detect as ukv_detect
import unified_kv_peer_fetch as ukv_pf


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="CUDA required")
def test_token_publish_graph_capture_and_param_update_bit_exact():
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    b, topk, n_req, page_size = 48, 1024, 16, 16
    topk_i32 = torch.randint(0, 6000, (b, topk), dtype=torch.int32, device=device)
    is_remote = torch.rand((b, topk), device=device) < 0.25
    is_valid = torch.ones((b,), dtype=torch.bool, device=device)
    t2r = torch.arange(b, dtype=torch.int32, device=device) // 3
    prefill_ids = torch.arange(1, n_req + 1, dtype=torch.int64, device=device)

    ctrl_ptr = ukv_pf.alloc_device(ukv_pf.control_bytes(), 0)
    try:
        cap = 8192
        m0 = torch.zeros(cap, dtype=torch.int64, device=device)
        w0 = torch.zeros(cap, dtype=torch.uint8, device=device)
        r0 = torch.zeros(cap, dtype=torch.int32, device=device)
        m1 = torch.zeros(cap, dtype=torch.int64, device=device)
        w1 = torch.zeros(cap, dtype=torch.uint8, device=device)
        r1 = torch.zeros(cap, dtype=torch.int32, device=device)

        off_g = torch.zeros(n_req + 1, dtype=torch.int32, device=device)
        pids_g = torch.zeros(cap, dtype=torch.int32, device=device)
        tot_g = torch.zeros(1, dtype=torch.int32, device=device)
        idx_g = torch.zeros((b, topk), dtype=torch.int32, device=device)
        cnt_g = torch.zeros(b, dtype=torch.int32, device=device)

        ukv_pf.ensure_token_publish_scratch(topk_i32, True, True)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            g.capture_begin(capture_error_mode="thread_local")
            ukv_pf.build_and_publish_plan_into(
                topk_i32,
                is_remote,
                is_valid,
                t2r,
                prefill_ids,
                n_req,
                page_size,
                1,
                2,
                ctrl_ptr,
                0,
                0,
                0,
                0,
                off_g,
                pids_g,
                tot_g,
                row_masks_out=m0,
                full_pages_per_request=4,
                whole_pages_out=w0,
                max_miss_pages=cap,
                staging_rows_out=r0,
                max_staging_rows=cap * page_size,
            )
            ukv_pf.map_staging_token_indices_out(
                topk_i32,
                is_remote,
                is_valid,
                t2r,
                off_g,
                pids_g,
                page_size,
                ctrl_ptr,
                0,
                idx_g,
                cnt_g,
                row_masks=m0,
                staging_rows=r0,
            )
            g.capture_end()
        g.instantiate()
        torch.accelerator.synchronize()

        mark_n, pub_n, map_n = ukv_pf.token_publish_graph_nodes(g.raw_cuda_graph())
        assert mark_n != 0 and pub_n != 0 and map_n != 0

        # Mutate inputs and retarget graph to partition 1 (fetch_seq=77, slot_base=512).
        topk_i32.copy_(
            torch.randint(0, 6000, (b, topk), dtype=torch.int32, device=device)
        )
        is_remote.copy_(torch.rand((b, topk), device=device) < 0.3)
        ukv_pf.update_token_publish_graph(
            g.raw_cuda_graph_exec(),
            mark_n,
            pub_n,
            map_n,
            77,
            512,
            cap,
            pids_g.numel(),
            m1.data_ptr(),
            w1.data_ptr(),
            m1.numel(),
            r1.data_ptr(),
            cap * page_size,
        )
        g.replay()
        torch.accelerator.synchronize()

        m_ref = torch.zeros_like(m1)
        w_ref = torch.zeros_like(w1)
        r_ref = torch.zeros_like(r1)
        idx_ref = torch.zeros_like(idx_g)
        cnt_ref = torch.zeros_like(cnt_g)
        off_ref, pids_ref, tot_ref = ukv_pf.build_and_publish_plan(
            topk_i32,
            is_remote,
            is_valid,
            t2r,
            prefill_ids,
            n_req,
            page_size,
            77,
            2,
            ctrl_ptr,
            0,
            0,
            0,
            512,
            row_masks_out=m_ref,
            full_pages_per_request=4,
            whole_pages_out=w_ref,
            max_miss_pages=cap,
            staging_rows_out=r_ref,
            max_staging_rows=cap * page_size,
        )
        ukv_pf.map_staging_token_indices_out(
            topk_i32,
            is_remote,
            is_valid,
            t2r,
            off_ref,
            pids_ref,
            page_size,
            ctrl_ptr,
            512,
            idx_ref,
            cnt_ref,
            row_masks=m_ref,
            staging_rows=r_ref,
        )
        torch.accelerator.synchronize()

        n_tot = int(tot_ref.item())
        assert n_tot > 100
        assert torch.equal(tot_g, tot_ref)
        assert torch.equal(off_g, off_ref)
        assert torch.equal(pids_g[:n_tot], pids_ref[:n_tot])
        assert torch.equal(m1[:n_tot], m_ref[:n_tot])
        assert torch.equal(w1[:n_tot], w_ref[:n_tot])
        assert torch.equal(r1[:n_tot], r_ref[:n_tot])
        assert torch.equal(cnt_g, cnt_ref)
        assert torch.equal(idx_g, idx_ref)
        assert int(m0.abs().sum().item()) == 0
    finally:
        ukv_pf.free_device(ctrl_ptr)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="CUDA required")
def test_dsv4_tokbuf_side_stream_fill_matches_inline():
    from vllm.v1.unified_kv.token_buffer import TokenBuffer

    device = torch.device("cuda:0")
    torch.manual_seed(11)
    page_block = 16
    slots = 64
    num_layers = 2
    b = 6
    width = 64
    # Build two identical token buffers: one inline, one stream
    tb_in = TokenBuffer(
        slots=slots,
        page_block=page_block,
        max_ids=4,
        max_rows=4,
        policy="lru",
        decay=0.7,
        device=device,
        fill_mode="inline",
        value_bytes=576,
        scale_bytes=8,
    )
    tb_st = TokenBuffer(
        slots=slots,
        page_block=page_block,
        max_ids=4,
        max_rows=4,
        policy="lru",
        decay=0.7,
        device=device,
        fill_mode="stream",
        value_bytes=576,
        scale_bytes=8,
    )
    # Override num_layers for isolated test
    tb_in_layers = type(
        "TBIn", (TokenBuffer,), {"num_layers": property(lambda s: num_layers)}
    )
    tb_st_layers = type(
        "TBSt", (TokenBuffer,), {"num_layers": property(lambda s: num_layers)}
    )
    tb_in.__class__ = tb_in_layers
    tb_st.__class__ = tb_st_layers

    tb_in.assign("r0", [2, 3, 4, 5])
    tb_in.assign("r1", [6, 7, 8, 9])
    tb_in.sync_rows(["r0", "r1"])
    tb_st.assign("r0", [2, 3, 4, 5])
    tb_st.assign("r1", [6, 7, 8, 9])
    tb_st.sync_rows(["r0", "r1"])

    topk = torch.randint(0, 512, (b, width), dtype=torch.int32, device=device)
    is_remote = torch.zeros((b, width), dtype=torch.uint8, device=device)
    is_remote[:, :8] = 1
    remote_indices = torch.full((b, width), -1, dtype=torch.int32, device=device)
    for r in range(b):
        remote_indices[r, :8] = torch.arange(
            r * 8, r * 8 + 8, dtype=torch.int32, device=device
        )
    remote_lens = torch.full((b,), 8, dtype=torch.int32, device=device)
    block_table = torch.full((2, 64), -1, dtype=torch.int32, device=device)
    t2r = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device=device)
    is_valid = torch.ones((b,), dtype=torch.bool, device=device)
    seq_lens = torch.tensor([512, 512], dtype=torch.int32, device=device)

    kv_in = torch.zeros((16, page_block, 584), dtype=torch.uint8, device=device)
    kv_st = torch.zeros_like(kv_in)
    staging = torch.randint(
        0, 255, (16, page_block, 584), dtype=torch.uint8, device=device
    )

    t_in = tb_in.tables()
    t_st = tb_st.tables()
    ukv_detect.tokbuf_fill(
        topk,
        is_remote,
        remote_indices,
        remote_lens,
        block_table,
        t2r,
        is_valid,
        kv_in,
        staging,
        page_block,
        t_in.tags,
        t_in.last,
        t_in.score,
        t_in.blocks,
        t_in.row_ids,
        seq_lens,
        t_in.stats,
        0,
        t_in.policy,
        t_in.log2_decay,
        value_bytes=576,
        scale_bytes=8,
    )
    assert tb_st.forks_fill(0)
    ukv_detect.tokbuf_fill(
        topk,
        is_remote,
        remote_indices,
        remote_lens,
        block_table,
        t2r,
        is_valid,
        kv_st,
        staging,
        page_block,
        t_st.tags,
        t_st.last,
        t_st.score,
        t_st.blocks,
        t_st.row_ids,
        seq_lens,
        t_st.stats,
        0,
        t_st.policy,
        t_st.log2_decay,
        *tb_st.fork_handles(0, ukv_detect),
        value_bytes=576,
        scale_bytes=8,
    )
    tb_st.fill_forked(0, ())
    tb_st.join_fill()
    torch.accelerator.synchronize()

    assert torch.equal(kv_in, kv_st)
    assert torch.equal(t_in.tags, t_st.tags)
    assert torch.equal(t_in.stats, t_st.stats)
