# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for hg19 P0 optimizations:
1. Direct single-cache _remote_tail on DSv4 584B staging_cache.
2. Per-phase HBM shadow + 1-launch Triton D2D commit for PP standalone BlockTables.
"""

from __future__ import annotations

import pytest
import torch

from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
from vllm.v1.unified_kv.sparse_mla_split import fused_merge_and_sink
from vllm.v1.worker.block_table import MultiGroupBlockTable


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="CUDA required")
def test_remote_tail_single_cache_matches_two_cache_on_dsv4_584b():
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    b, h, d, dv = 48, 64, 512, 512
    nb, ps = 128, 16
    sc_flat = torch.zeros((nb, ps * 584), dtype=torch.uint8, device=device)
    tok = sc_flat[:, : ps * 576].view(nb, ps, 576)
    tok[..., :448] = (
        (torch.randn((nb, ps, 448), dtype=torch.bfloat16, device=device) * 0.2)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    tok[..., 448:576] = (
        torch.randn((nb, ps, 64), dtype=torch.bfloat16, device=device) * 0.1
    ).view(torch.uint8)
    sc_flat[:, ps * 576 :].fill_(127)
    sc = sc_flat.view(nb, ps, 1, 584)
    swa_cache = torch.zeros((32, 64, 1, 584), dtype=torch.uint8, device=device)

    q = torch.randn((b, 1, h, d), dtype=torch.bfloat16, device=device) * 0.1
    swa_idx = torch.zeros((b, 1, 512), dtype=torch.int32, device=device)
    z_lens = torch.zeros(b, dtype=torch.int32, device=device)
    r_lens = torch.randint(0, 320, (b,), dtype=torch.int32, device=device)
    r_lens[0] = 0
    r_lens[1] = 1
    r_lens[2] = 64
    r_lens[3] = 512
    r_idx = torch.full((b, 1, 1024), -1, dtype=torch.int32, device=device)
    for i in range(b):
        L = int(r_lens[i].item())
        if L > 0:
            r_idx[i, 0, :L] = torch.randint(
                0, nb * ps, (L,), dtype=torch.int32, device=device
            )

    scale = d**-0.5
    o_ref, l_ref = flash_mla_with_kvcache(
        q=q,
        k_cache=swa_cache,
        block_table=None,
        head_dim_v=dv,
        tile_scheduler_metadata=get_mla_metadata()[0],
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=swa_idx,
        topk_length=z_lens,
        softmax_scale=scale,
        attn_sink=None,
        extra_k_cache=sc,
        extra_indices_in_kvcache=r_idx,
        extra_topk_length=r_lens,
    )
    o_one, l_one = flash_mla_with_kvcache(
        q=q,
        k_cache=sc,
        block_table=None,
        head_dim_v=dv,
        tile_scheduler_metadata=get_mla_metadata()[0],
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=r_idx,
        topk_length=r_lens,
        softmax_scale=scale,
        attn_sink=None,
    )
    local_out = torch.randn((b, 1, h, dv), dtype=torch.bfloat16, device=device)
    local_lse = torch.randn((b, h, 1), dtype=torch.float32, device=device)
    sink = torch.randn((h,), dtype=torch.float32, device=device)
    m_ref = fused_merge_and_sink(local_out, local_lse, o_ref, l_ref, sink)
    m_one = fused_merge_and_sink(local_out, local_lse, o_one, l_one, sink)
    assert torch.isfinite(m_one).all()
    assert (m_ref - m_one).abs().max().item() < 2e-3
    assert (m_ref[0] - m_one[0]).abs().max().item() == 0.0


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="CUDA required")
def test_pp_phase_shadow_matches_reference_across_phases_and_mutations():
    device = torch.device("cuda:0")
    max_num_reqs = 16
    shadow_rows = 8
    max_model_len = 8192
    block_sizes = [64, 64, 64, 256, 64, 64]
    kernel_block_sizes = [4, 8, 64, 256, 64, 64]
    stacked = [[4, 5]]

    def make_mgbt() -> MultiGroupBlockTable:
        return MultiGroupBlockTable(
            max_num_reqs=max_num_reqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=256,
            pin_memory=True,
            device=device,
            block_sizes=block_sizes,
            kernel_block_sizes=kernel_block_sizes,
            stacked_group_families=stacked,
        )

    p0 = make_mgbt()
    p1 = make_mgbt()
    p1.share_device_buffers(p0)
    assert p0.enable_pp_shadow(shadow_rows, eligible_groups=[0, 1, 2, 3]) == 4
    assert p1.enable_pp_shadow(shadow_rows, eligible_groups=[0, 1, 2, 3]) == 4

    # Phase 0: add 3 requests with longer rows (3 hybrid blocks = 48 kernel cols)
    for r in range(3):
        p0.add_row(
            ([10 + r, 20 + r, 30 + r], [1 + r, 2 + r], [5 + r], [1], [7 + r], [8 + r]),
            r,
        )
    p0.commit_block_table(3)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p0[g].block_table.gpu[:3], p0[g].block_table.cpu[:3].to(device)
        )

    # Simulate CompressorMetadataBuilder in-place clamp_(min=0) on shared_gpu!
    p0[0].block_table.gpu[:3].clamp_(min=0)

    # Phase 1 takes over with shorter rows (tests shrunk-tail zeroing!)
    for t in p1.block_tables:
        t.mark_dirty(shadow=False)
    for r in range(2):
        p1.add_row(([100 + r], [50 + r], [60 + r], [2], [70 + r], [80 + r]), r)
    p1.commit_block_table(2)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p1[g].block_table.gpu[:2], p1[g].block_table.cpu[:2].to(device)
        )

    # Phase 0 returns and appends 1 block (incremental _upload_shadow_cells path!)
    for t in p0.block_tables:
        t.mark_dirty(shadow=False)
    p0.append_row(([40], [3], [9], [2], [11], [12]), 0)
    p0.append_row(([42], [5], [10], [], [13], [14]), 2)
    for g in range(4):
        assert p0[g]._shadow_dirty_start >= min(p0[g]._shadow_dirty_end, 3)
        assert len(p0[g]._shadow_appended) > 0
    p0.commit_block_table(3)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p0[g].block_table.gpu[:3], p0[g].block_table.cpu[:3].to(device)
        )

    # Swap, clear, move
    p0.swap_row(0, 2)
    p0.clear_row(1)
    p0.move_row(2, 1)
    p0.commit_block_table(2)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p0[g].block_table.gpu[:2], p0[g].block_table.cpu[:2].to(device)
        )

    # Fallback when num_reqs > shadow_rows (10 > 8), then returning to <= shadow_rows
    for r in range(2, 10):
        p0.add_row(([200 + r], [300 + r], [400 + r], [3], [500 + r], [600 + r]), r)
    p0.commit_block_table(10)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p0[g].block_table.gpu[:10], p0[g].block_table.cpu[:10].to(device)
        )
    p0.append_row(([999], [888], [777], [4], [666], [555]), 3)
    p0.commit_block_table(4)
    torch.accelerator.synchronize()
    for g in range(6):
        assert torch.equal(
            p0[g].block_table.gpu[:4], p0[g].block_table.cpu[:4].to(device)
        )
