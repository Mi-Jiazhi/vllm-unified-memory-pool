# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch


def test_sparse_flashmla_metadata_smoke():
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)

    device = torch.device("cuda")
    batch_size = 1
    seqlen_q = 1
    num_heads_q = 128
    num_heads_k = 1
    q_seq_per_hk = seqlen_q * num_heads_q // num_heads_k
    topk = 128

    cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)

    tile_md, num_splits = fm.get_mla_metadata(
        cache_seqlens,
        q_seq_per_hk,
        num_heads_k,
        num_heads_q=num_heads_q,
        topk=topk,
        is_fp8_kvcache=True,
    )
    assert isinstance(tile_md, fm.FlashMLASchedMeta)
    assert tile_md.tile_scheduler_metadata is None
    assert tile_md.num_splits is None
    assert num_splits is None


def test_sparse_flashmla_decode_smoke():
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)

    device = torch.device("cuda")
    batch_size = 1
    seqlen_q = 1
    num_heads_q = 64
    head_dim_k = 576
    head_dim_v = 512
    num_heads_k = 1
    page_block_size = 64
    bytes_per_token = 656
    topk = 128

    # Metadata
    q_seq_per_hk = seqlen_q * num_heads_q // num_heads_k
    # q_heads_per_hk = num_heads_q // num_heads_k
    cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
    tile_md, num_splits = fm.get_mla_metadata(
        cache_seqlens,
        q_seq_per_hk,
        num_heads_k,
        num_heads_q=num_heads_q,
        topk=topk,
        is_fp8_kvcache=True,
    )

    # Inputs
    q = torch.zeros(
        (batch_size, seqlen_q, num_heads_q, head_dim_k),
        dtype=torch.bfloat16,
        device=device,
    )
    k_cache = torch.zeros(
        (1, page_block_size, num_heads_k, bytes_per_token),
        dtype=torch.uint8,
        device=device,
    )
    indices = torch.zeros(
        (batch_size, seqlen_q, topk), dtype=torch.int32, device=device
    )

    block_table = torch.zeros((batch_size, 128), dtype=torch.int32, device=device)
    out, lse = fm.flash_mla_with_kvcache(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_md,
        num_splits,
        indices=indices,
        is_fp8_kvcache=True,
    )
    assert out.shape[0] == batch_size
    assert out.shape[-1] == head_dim_v
    assert lse.shape[0] == batch_size


def test_sparse_flashmla_prefill_smoke():
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)

    device = torch.device("cuda")
    s_q = 1
    s_kv = 1
    h_q = 64  # kernel expects multiple of 64
    h_kv = 1
    d_qk = 576
    d_v = 512
    topk = 128

    q = torch.zeros((s_q, h_q, d_qk), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((s_kv, h_kv, d_qk), dtype=torch.bfloat16, device=device)
    indices = torch.zeros((s_q, h_kv, topk), dtype=torch.int32, device=device)

    out, max_logits, lse = fm.flash_mla_sparse_fwd(q, kv, indices, 1.0, d_v)
    assert out.shape == (s_q, h_q, d_v)
    assert max_logits.shape == (s_q, h_q)
    assert lse.shape == (s_q, h_q)


_V32_TOPK = 512
_V32_PAGE = 64
_V32_BLOCKS = 32


def _v32_decode_inputs(batch_size: int, seed: int, num_heads: int = 64):
    """Random V3.2 fp8 KV cache (656 B/token), queries, and per-row lengths."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (_V32_BLOCKS, _V32_PAGE)
    nope = torch.randn(*shape, 512, device=device, generator=gen)
    scales = torch.rand(*shape, 4, device=device, generator=gen) * 0.5 + 0.75
    rope = torch.randn(*shape, 64, device=device, generator=gen)
    kv = torch.cat(
        [
            nope.to(torch.float8_e4m3fn).view(torch.uint8),
            scales.view(torch.uint8),
            rope.to(torch.bfloat16).view(torch.uint8),
        ],
        dim=-1,
    ).unsqueeze(2)
    q = torch.randn(batch_size, 1, num_heads, 576, device=device, generator=gen)
    q = (q * 0.05).to(torch.bfloat16)
    lengths = torch.randint(
        0, _V32_TOPK + 1, (batch_size,), device=device, generator=gen
    )
    edges = torch.tensor([0, 1, 63, 64, 65, _V32_TOPK], device=device)
    n = min(batch_size, edges.numel())
    lengths[:n] = edges[:n]
    indices = torch.randint(
        0,
        _V32_BLOCKS * _V32_PAGE,
        (batch_size, 1, _V32_TOPK),
        device=device,
        generator=gen,
    )
    return kv, q, lengths.to(torch.int32), indices.to(torch.int32)


def _v32_decode(fm, q, kv, indices, topk_length=None, sched_meta=None):
    return fm.flash_mla_with_kvcache(
        q=q,
        k_cache=kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=sched_meta or fm.get_mla_metadata()[0],
        softmax_scale=576**-0.5,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
    )


def _masked_tail(indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    width = indices.shape[-1]
    keep = torch.arange(width, device=indices.device) < lengths.view(-1, 1, 1)
    return torch.where(keep, indices, -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("batch_size", [1, 8, 37])
@pytest.mark.parametrize("num_heads", [64, 128])
@pytest.mark.parametrize("tail", ["valid", "int_max"])
def test_sparse_flashmla_v32_decode_topk_length(batch_size, num_heads, tail):
    """V3.2 decode with topk_length matches -1 masking of the same tail."""
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)
    kv, q, lengths, indices = _v32_decode_inputs(
        batch_size, seed=batch_size, num_heads=num_heads
    )
    ref_out, ref_lse = _v32_decode(fm, q, kv, _masked_tail(indices, lengths))
    if tail == "int_max":
        indices = torch.where(
            _masked_tail(indices, lengths) >= 0, indices, torch.iinfo(torch.int32).max
        )
    out, lse = _v32_decode(fm, q, kv, indices, topk_length=lengths)
    torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-4)
    empty = lengths == 0
    assert torch.all(out[empty] == 0)
    assert torch.all(lse[empty] == float("inf"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("batch_size", [1, 8, 37, 100])
@pytest.mark.parametrize("num_heads", [64, 128])
def test_sparse_flashmla_v32_decode_topk_length_full_width_plan(batch_size, num_heads):
    """A plan made without topk_length serves any lengths, including splits
    left with no blocks; at full length it is bit-exact with no lengths."""
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)
    kv, q, edge_lengths, indices = _v32_decode_inputs(
        batch_size, seed=batch_size, num_heads=num_heads
    )
    meta = fm.get_mla_metadata()[0]
    _v32_decode(fm, q, kv, indices, sched_meta=meta)
    gen = torch.Generator(device=q.device).manual_seed(7)
    rows = torch.arange(batch_size, device=q.device)
    for lengths in (
        edge_lengths,
        torch.randint(0, 130, (batch_size,), device=q.device, generator=gen),
        torch.randint(0, _V32_TOPK + 1, (batch_size,), device=q.device, generator=gen),
        torch.zeros(batch_size, device=q.device),
        torch.full((batch_size,), _V32_TOPK, device=q.device),
        *(_V32_PAGE * n - rows % 3 for n in (1, 2, 4, 7)),
        torch.where(rows % 2 == 0, _V32_PAGE, _V32_TOPK),
    ):
        lengths = lengths.to(torch.int32)
        masked = _masked_tail(indices, lengths)
        ref_out, ref_lse = _v32_decode(fm, q, kv, masked, sched_meta=meta)
        out, lse = _v32_decode(fm, q, kv, indices, topk_length=lengths, sched_meta=meta)
        if torch.all(lengths == _V32_TOPK):
            assert torch.equal(out, ref_out)
            assert torch.equal(lse, ref_lse)
        torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-4)
        empty = lengths == 0
        assert torch.all(out[empty] == 0)
        assert torch.all(lse[empty] == float("inf"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sparse_flashmla_v32_decode_topk_length_graph_replay():
    """A captured call re-plans from the lengths' current values on replay."""
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)
    batch_size = 8
    kv, q, first, indices = _v32_decode_inputs(batch_size, seed=1)
    second = torch.randint(
        0, 128, (batch_size,), dtype=torch.int32, device=first.device
    )
    lengths = first.clone()
    _v32_decode(fm, q, kv, indices, topk_length=lengths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = _v32_decode(fm, q, kv, indices, topk_length=lengths)
    for values in (first, second):
        lengths.copy_(values)
        graph.replay()
        ref_out, ref_lse = _v32_decode(fm, q, kv, _masked_tail(indices, values))
        torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-4)


def test_deepseek_v4_prefill_chunk_planning_expands_for_short_sequences():
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    metadata = DeepseekSparseSWAMetadata(
        block_table=torch.empty(0, dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int32),
        block_size=64,
        num_prefills=5,
        prefill_seq_lens_cpu=torch.tensor([80, 96, 112, 128, 144], dtype=torch.int32),
        prefill_query_lens_cpu=torch.tensor([4, 4, 4, 4, 4], dtype=torch.int32),
        prefill_window_size=64,
        prefill_max_model_len=1024,
        prefill_max_num_batched_tokens=128,
    )

    chunk_plan = metadata.get_prefill_chunk_plan(compress_ratio=4, prefill_chunk_size=4)

    # the adaptive plan keeps all 5 in one chunk
    assert chunk_plan == [(0, 5, 36, 103)]


def test_flashinfer_sparse_indices_cache(monkeypatch):
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as flashinfer_mod
    from vllm.models.deepseek_v4.sparse_mla import DeepseekV4FlashMLAMetadata
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    builder_calls = 0

    def fake_build(*args, **kwargs):
        nonlocal builder_calls
        builder_calls += 1
        return (
            torch.tensor([[builder_calls]], dtype=torch.int32),
            torch.tensor([builder_calls], dtype=torch.int32),
        )

    monkeypatch.setattr(
        flashinfer_mod, "build_flashinfer_mixed_sparse_indices", fake_build
    )

    def make_attn(compress_ratio: int, topk_width: int):
        attn = object.__new__(flashinfer_mod.DeepseekV4FlashInferMLAAttention)
        attn.compress_ratio = compress_ratio
        attn.window_size = 4
        attn.topk_indices_buffer = torch.tensor(
            [[0, 1], [2, 3], [4, 5]], dtype=torch.int32
        )[:, :topk_width]
        return attn

    def make_swa_metadata():
        return DeepseekSparseSWAMetadata(
            block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
            block_size=64,
            seq_lens=torch.tensor([8, 10], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 3], dtype=torch.int32),
            token_to_req_indices=torch.tensor([0, 1, 1], dtype=torch.int32),
            decode_swa_indices=torch.tensor([[5, 6, -1, -1]], dtype=torch.int32),
            decode_swa_lens=torch.tensor([2], dtype=torch.int32),
            is_valid_token=torch.tensor([True], dtype=torch.bool),
            num_decodes=1,
            num_prefills=1,
            num_decode_tokens=1,
            num_prefill_tokens=2,
        )

    def make_flashmla_metadata():
        return DeepseekV4FlashMLAMetadata(
            num_reqs=2,
            max_query_len=2,
            max_seq_len=10,
            num_actual_tokens=3,
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
            slot_mapping=torch.tensor([0, 1, 2], dtype=torch.int64),
            block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            req_id_per_token=torch.tensor([0, 1, 1], dtype=torch.int32),
            block_size=256,
            topk_tokens=2,
            c128a_global_decode_topk_indices=torch.tensor(
                [[[9, 10]]], dtype=torch.int32
            ),
            c128a_decode_topk_lens=torch.tensor([2], dtype=torch.int32),
            c128a_prefill_topk_indices=torch.tensor(
                [[0, 1], [1, 2]], dtype=torch.int32
            ),
        )

    swa_attn = make_attn(1, 0)
    swa_metadata = make_swa_metadata()
    _, _, sparse_indices_first, sparse_lens_first = (
        swa_attn._build_sparse_index_metadata(
            kv_cache=None,
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=swa_metadata,
            attn_metadata=None,
            swa_only=True,
        )
    )
    _, _, sparse_indices_second, sparse_lens_second = (
        swa_attn._build_sparse_index_metadata(
            kv_cache=None,
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=swa_metadata,
            attn_metadata=None,
            swa_only=True,
        )
    )
    assert builder_calls == 1
    assert sparse_indices_first is sparse_indices_second
    assert sparse_lens_first is sparse_lens_second

    c128a_attn = make_attn(128, 2)
    c128a_metadata = make_swa_metadata()
    c128a_flashmla_md = make_flashmla_metadata()
    _, _, sparse_indices_first, sparse_lens_first = (
        c128a_attn._build_sparse_index_metadata(
            kv_cache=torch.empty((1, 2, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=c128a_metadata,
            attn_metadata=c128a_flashmla_md,
            swa_only=False,
        )
    )
    _, _, sparse_indices_second, sparse_lens_second = (
        c128a_attn._build_sparse_index_metadata(
            kv_cache=torch.empty((1, 2, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=c128a_metadata,
            attn_metadata=c128a_flashmla_md,
            swa_only=False,
        )
    )

    assert builder_calls == 2
    assert sparse_indices_first is sparse_indices_second
    assert sparse_lens_first is sparse_lens_second

    c4a_attn = make_attn(4, 2)
    c4a_metadata = make_swa_metadata()
    c4a_flashmla_md = make_flashmla_metadata()
    c4a_flashmla_md.c128a_global_decode_topk_indices = None
    c4a_flashmla_md.c128a_decode_topk_lens = None
    c4a_flashmla_md.c128a_prefill_topk_indices = None
    _, _, sparse_indices_third, sparse_lens_third = (
        c4a_attn._build_sparse_index_metadata(
            kv_cache=torch.empty((1, 2, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=c4a_metadata,
            attn_metadata=c4a_flashmla_md,
            swa_only=False,
        )
    )
    _, _, sparse_indices_fourth, sparse_lens_fourth = (
        c4a_attn._build_sparse_index_metadata(
            kv_cache=torch.empty((1, 2, 512), dtype=torch.bfloat16),
            swa_k_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16),
            swa_metadata=c4a_metadata,
            attn_metadata=c4a_flashmla_md,
            swa_only=False,
        )
    )

    assert builder_calls == 4
    assert sparse_indices_third is not sparse_indices_fourth
    assert sparse_lens_third is not sparse_lens_fourth


def _make_swa_builder(window: int = 8, block_size: int = 16, decode_threshold: int = 1):
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
    )

    builder = object.__new__(DeepseekSparseSWAMetadataBuilder)
    builder.layer_names = ["swa"]
    builder.kv_cache_spec = None
    builder.device = torch.device("cuda")
    builder.window_size = window
    builder.block_size = block_size
    builder.max_model_len = 1024
    builder.max_num_batched_tokens = 64
    builder.decode_threshold = decode_threshold
    builder._decode_group = None
    builder._layer_types = {"swaonly"}
    max_tokens = builder.max_num_batched_tokens
    builder.token_to_req_indices = torch.zeros(
        max_tokens, dtype=torch.int32, device=builder.device
    )
    builder.is_valid_token = torch.zeros(
        max_tokens, dtype=torch.bool, device=builder.device
    )
    builder.decode_swa_indices = torch.zeros(
        max_tokens, 1, window, dtype=torch.int32, device=builder.device
    )
    builder.decode_swa_lens = torch.zeros(
        max_tokens, dtype=torch.int32, device=builder.device
    )
    builder.prefill_swa_indices = torch.zeros(
        max_tokens, 1, window, dtype=torch.int32, device=builder.device
    )
    builder.prefill_swa_lens = torch.zeros(
        max_tokens, dtype=torch.int32, device=builder.device
    )
    return builder


def _make_swa_cm(block_table: torch.Tensor, slot_mapping: torch.Tensor):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    device = block_table.device
    num_reqs = block_table.shape[0]
    query_start_loc = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    query_start_loc_cpu = torch.arange(num_reqs + 1, dtype=torch.int32)
    seq_lens = torch.tensor([64, 96, 40, 128], dtype=torch.int32, device=device)
    seq_lens = seq_lens[:num_reqs]
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_reqs,
        max_query_len=1,
        max_seq_len=int(seq_lens.max()),
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
        positions=torch.zeros(num_reqs, dtype=torch.int64),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_swa_update_block_table_matches_fresh_build():
    """update_block_table must equal a fresh build on the same group inputs.

    The packed-group metadata cache reuses one build across groups of the
    same spec; this pins the per-group re-derivation (block table, slot
    mapping, SWA window indices) against a from-scratch build.
    """
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)

    device = torch.device("cuda")
    num_reqs, num_blocks, window = 4, 8, 8
    table_a = torch.arange(num_reqs * num_blocks, dtype=torch.int32, device=device)
    table_a = table_a.reshape(num_reqs, num_blocks) % 97
    table_b = (table_a * 3 + 5) % 211
    slots_a = torch.arange(num_reqs, dtype=torch.int64)
    slots_b = slots_a + 100

    builder_a = _make_swa_builder(window=window)
    builder_b = _make_swa_builder(window=window)
    cm_a = _make_swa_cm(table_a, slots_a)
    cm_b = _make_swa_cm(table_b, slots_b)

    meta_a = builder_a.build(common_prefix_len=0, common_attn_metadata=cm_a)
    meta_b_fresh = builder_b.build(common_prefix_len=0, common_attn_metadata=cm_b)
    meta_b_upd = builder_a.update_block_table(
        meta_a, cm_b.block_table_tensor, cm_b.slot_mapping
    )

    assert meta_b_upd is not meta_a
    assert meta_b_upd.block_table is cm_b.block_table_tensor
    assert meta_b_upd.slot_mapping is cm_b.slot_mapping
    for field in (
        "is_valid_token",
        "token_to_req_indices",
        "decode_swa_indices",
        "decode_swa_lens",
    ):
        got = getattr(meta_b_upd, field)
        want = getattr(meta_b_fresh, field)
        assert torch.equal(got, want), field
    # Cross-group shared fields stay identical objects/values.
    assert meta_b_upd.seq_lens is meta_a.seq_lens
    assert meta_b_upd.unified_kv_request_ids is meta_a.unified_kv_request_ids


def _make_swa_decode_members(num_groups: int, window: int, decode_threshold: int = 1):
    from types import SimpleNamespace

    members = []
    for gid in range(num_groups):
        builder = _make_swa_builder(window=window, decode_threshold=decode_threshold)
        # Deliberately vary row stride; groups do not share physical indices.
        storage = torch.arange(
            8 * (80 + gid), dtype=torch.int32, device="cuda"
        ).reshape(8, 80 + gid)
        table = SimpleNamespace(
            block_table=SimpleNamespace(gpu=(storage + 1000 * gid)[:, :80]),
            slot_mapping=SimpleNamespace(
                gpu=torch.full((64,), -1, dtype=torch.int64, device="cuda")
            ),
            pcp_world_size=1,
            dcp_world_size=1,
        )
        members.append((builder, table))
    return members


def _disable_swa_tile_scheduler(monkeypatch):
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
    )

    monkeypatch.setattr(
        DeepseekSparseSWAMetadataBuilder,
        "build_tile_scheduler",
        lambda self, count: dict.fromkeys(("swaonly", "c4a", "c128a", "c4a_remote")),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("num_groups", [3, 10])
@pytest.mark.parametrize("window", [8, 80, 1031])
def test_grouped_swa_decode_matches_per_group(monkeypatch, num_groups, window):
    from dataclasses import replace

    import vllm.v1.attention.backends.mla.sparse_swa as swa
    from vllm.v1.attention.backend import CommonAttentionMetadata

    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(num_groups, window)
    references = [_make_swa_builder(window=window) for _ in members]
    group = swa.DeepseekSparseSWADecodeGroup(members)
    descriptor_ptr = group.descriptors.data_ptr()
    buffer_names = (
        "is_valid_token",
        "token_to_req_indices",
        "decode_swa_indices",
        "decode_swa_lens",
    )
    addresses = [
        tuple(getattr(builder, name).data_ptr() for name in buffer_names)
        + (table.block_table.gpu.data_ptr(), table.slot_mapping.gpu.data_ptr())
        for builder, table in members
    ]
    calls = 0
    kernel = swa._compute_grouped_swa_decode_kernel

    class CountLaunches:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def run(*args, **kwargs):
                nonlocal calls
                calls += 1
                return launch(*args, **kwargs)

            return run

    monkeypatch.setattr(swa, "_compute_grouped_swa_decode_kernel", CountLaunches())
    seq_lens = torch.empty(8, dtype=torch.int32, device="cuda")
    previous_query = None
    # Equal-sized consecutive steps must still rebuild; then shrink and grow.
    steps = [(6, 8), (6, 8), (2, 4), (7, 8), (8, 8), (3, 3), (0, 4)]
    for step, (actual, padded) in enumerate(steps):
        calls_before = calls
        query_cpu = torch.arange(padded + 1, dtype=torch.int32).clamp_max_(actual)
        assert query_cpu is not previous_query
        previous_query = query_cpu
        seq_cpu = torch.tensor([1, 7, 16, 17, 63, 90, 1024, 1055], dtype=torch.int32)
        seq_cpu.add_(step)
        seq_lens.copy_(seq_cpu)
        cms = []
        expected = []
        query_gpu = query_cpu.to("cuda")
        for gid, ((builder, table), reference) in enumerate(
            zip(members, references, strict=True)
        ):
            table.block_table.gpu.add_(step + 1)
            slots = table.slot_mapping.gpu
            slots.fill_(-1)
            slots[:actual] = torch.arange(actual, dtype=torch.int64, device="cuda")
            if actual and gid % 2:
                slots[gid % actual] = -1
            builder.decode_swa_lens.fill_(123)
            builder.token_to_req_indices.fill_(123)
            builder.is_valid_token.fill_(True)
            cm = CommonAttentionMetadata(
                query_start_loc=query_gpu,
                query_start_loc_cpu=query_cpu,
                seq_lens=seq_lens[:padded],
                seq_lens_cpu_upper_bound=seq_cpu[:padded],
                num_reqs=padded,
                num_actual_tokens=padded,
                max_query_len=1,
                max_seq_len=1200,
                block_table_tensor=table.block_table.gpu[:padded],
                # Exercise a slot view larger than the unpadded metadata, too.
                slot_mapping=slots[:8],
            )
            cms.append(cm)
            expected.append(reference.build(0, cm))

        def unexpected_repeat(*args, **kwargs):
            pytest.fail("grouped decode must not rebuild the CPU token map")

        with monkeypatch.context() as grouped_only:
            grouped_only.setattr(torch, "repeat_interleave", unexpected_repeat)
            metadata = [members[0][0].build(0, cms[0])]
            for (builder, _), cm in zip(members[1:], cms[1:], strict=True):
                metadata.append(
                    builder.update_block_table(
                        metadata[0], cm.block_table_tensor, cm.slot_mapping
                    )
                )
            # Capture builds every member separately; no buffers may be swapped.
            for (builder, _), cm in zip(members, cms, strict=True):
                captured = builder.build_for_cudagraph_capture(cm)
                for name in buffer_names:
                    assert getattr(captured, name).untyped_storage().data_ptr() == (
                        getattr(builder, name).untyped_storage().data_ptr()
                    )
        assert calls == calls_before + 1
        assert group.query_start_loc_cpu is query_cpu
        assert group.num_actual_tokens == actual
        assert group.num_decode_tokens == padded
        assert group.descriptors.data_ptr() == descriptor_ptr

        for gid, ((builder, table), got, want) in enumerate(
            zip(members, metadata, expected, strict=True)
        ):
            assert got.block_table is cms[gid].block_table_tensor
            assert got.slot_mapping is cms[gid].slot_mapping
            assert torch.equal(got.is_valid_token, want.is_valid_token)
            assert torch.equal(got.token_to_req_indices, want.token_to_req_indices)
            assert torch.equal(got.decode_swa_lens, want.decode_swa_lens)
            valid = want.is_valid_token[:padded]
            # The old kernel leaves invalid-token indices undefined. For every
            # valid token compare the entire window, including its -1 suffix.
            assert torch.equal(
                got.decode_swa_indices[valid], want.decode_swa_indices[valid]
            )
            assert torch.count_nonzero(builder.decode_swa_lens[padded:]) == 0
            assert torch.count_nonzero(builder.token_to_req_indices[actual:]) == 0
            assert torch.count_nonzero(builder.is_valid_token[actual:]) == 0
            current = tuple(
                getattr(builder, name).data_ptr() for name in buffer_names
            ) + (table.block_table.gpu.data_ptr(), table.slot_mapping.gpu.data_ptr())
            assert current == addresses[gid]
            for name in buffer_names:
                assert getattr(got, name).untyped_storage().data_ptr() == (
                    getattr(builder, name).untyped_storage().data_ptr()
                )
            assert got.seq_lens is metadata[0].seq_lens

        # A fresh view with identical values must not hit the previous-step key.
        next_query = query_cpu.view_as(query_cpu)
        next_metadata = replace(metadata[0], query_start_loc_cpu=next_query)
        members[-1][0].update_block_table(
            next_metadata, cms[-1].block_table_tensor, cms[-1].slot_mapping
        )
        assert calls == calls_before + 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_swa_decode_rejects_nonidentity_requests(monkeypatch):
    from dataclasses import replace

    import vllm.v1.attention.backends.mla.sparse_swa as swa

    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(3, 8)
    group = swa.DeepseekSparseSWADecodeGroup(members)
    builder, table = members[0]
    slots = table.slot_mapping.gpu[:4]
    slots[:2] = 0
    cm = _make_swa_cm(table.block_table.gpu[:4], slots)
    # The second token belongs to request 2, not request 1.
    query_cpu = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32)
    cm = replace(
        cm, query_start_loc_cpu=query_cpu, query_start_loc=query_cpu.to("cuda")
    )
    assert not group.ensure(query_cpu, cm.seq_lens, cm.num_actual_tokens)
    got = builder.build(0, cm)
    want = _make_swa_builder().build(0, cm)
    assert torch.equal(got.token_to_req_indices, want.token_to_req_indices)
    assert got.token_to_req_indices.tolist() == [0, 2]
    assert torch.equal(got.decode_swa_lens, want.decode_swa_lens)
    assert torch.equal(got.decode_swa_indices[:2], want.decode_swa_indices[:2])
    assert not group._ready


def _draft_step_cms(members, step, actual, padded, query_len, seq_lens):
    """One MTP decode step: ``query_len`` tokens per request, empty padding."""
    from vllm.v1.attention.backend import CommonAttentionMetadata

    tokens, padded_tokens = actual * query_len, padded * query_len
    query_cpu = torch.arange(padded + 1, dtype=torch.int32) * query_len
    query_cpu.clamp_max_(tokens)
    seq_cpu = torch.tensor([3, 7, 16, 17, 63, 90, 1024, 1055], dtype=torch.int32)
    seq_cpu.add_(step)
    seq_lens.copy_(seq_cpu)
    query_gpu = query_cpu.to("cuda")
    cms = []
    for gid, (builder, table) in enumerate(members):
        table.block_table.gpu.add_(step + 1)
        slots = table.slot_mapping.gpu
        slots.fill_(-1)
        slots[:tokens] = torch.arange(tokens, dtype=torch.int64, device="cuda")
        if tokens and gid % 2:
            slots[gid % tokens] = -1
        builder.decode_swa_lens.fill_(123)
        builder.token_to_req_indices.fill_(123)
        cms.append(
            CommonAttentionMetadata(
                query_start_loc=query_gpu,
                query_start_loc_cpu=query_cpu,
                seq_lens=seq_lens[:padded],
                seq_lens_cpu_upper_bound=seq_cpu[:padded],
                num_reqs=padded,
                num_actual_tokens=padded_tokens,
                max_query_len=query_len,
                max_seq_len=1200,
                block_table_tensor=table.block_table.gpu[:padded],
                slot_mapping=slots[:padded_tokens],
            )
        )
    return cms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("window", [8, 80, 1031])
def test_grouped_swa_decode_matches_per_group_with_drafts(monkeypatch, window):
    """Under MTP every request has 1 + k query tokens, each with its own
    window ending at its own position; one launch still covers all groups."""
    import vllm.v1.attention.backends.mla.sparse_swa as swa

    query_len = 3
    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(3, window, decode_threshold=query_len)
    group = swa.DeepseekSparseSWADecodeGroup(members)
    seq_lens = torch.empty(8, dtype=torch.int32, device="cuda")
    for step, (actual, padded) in enumerate([(6, 8), (2, 4), (8, 8), (0, 4)]):
        cms = _draft_step_cms(members, step, actual, padded, query_len, seq_lens)
        expected = [
            _make_swa_builder(window=window, decode_threshold=query_len).build(0, cm)
            for cm in cms
        ]
        metadata = [members[0][0].build(0, cms[0])]
        for (builder, _), cm in zip(members[1:], cms[1:], strict=True):
            metadata.append(
                builder.update_block_table(
                    metadata[0], cm.block_table_tensor, cm.slot_mapping
                )
            )
        assert group._ready and group.num_actual_tokens == actual * query_len
        for got, want in zip(metadata, expected, strict=True):
            assert torch.equal(got.is_valid_token, want.is_valid_token)
            assert torch.equal(got.token_to_req_indices, want.token_to_req_indices)
            assert torch.equal(got.decode_swa_lens, want.decode_swa_lens)
            valid = want.is_valid_token
            assert torch.equal(
                got.decode_swa_indices[valid], want.decode_swa_indices[valid]
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_swa_decode_rejects_uneven_draft_counts(monkeypatch):
    import vllm.v1.attention.backends.mla.sparse_swa as swa

    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(3, 8, decode_threshold=3)
    group = swa.DeepseekSparseSWADecodeGroup(members)
    seq_lens = torch.full((4,), 64, dtype=torch.int32, device="cuda")
    for starts in ([0, 3, 5, 8], [0, 3, 3, 6], [0, 2, 4, 7]):
        assert not group.ensure(torch.tensor(starts, dtype=torch.int32), seq_lens, 8)
        assert not group._ready
    assert group.ensure(torch.tensor([0, 3, 6, 6], dtype=torch.int32), seq_lens, 9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_swa_decode_refresh_preserves_descriptor(monkeypatch):
    import vllm.v1.attention.backends.mla.sparse_swa as swa

    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(3, 8)
    group = swa.DeepseekSparseSWADecodeGroup(members)
    descriptor = group.descriptors
    expected = descriptor.clone()
    query = torch.arange(5, dtype=torch.int32)
    seq_lens = torch.full((4,), 64, dtype=torch.int32, device="cuda")
    assert group.ensure(query, seq_lens, 4)
    descriptor.zero_()
    group.refresh()
    assert group.descriptors is descriptor
    assert torch.equal(descriptor, expected)
    assert group.query_start_loc_cpu is None
    assert not group._ready
    for builder, table in members:
        table.slot_mapping.gpu[:4] = 0
        builder.decode_swa_lens.fill_(123)
    assert group.ensure(query, seq_lens, 4)
    for builder, _ in members:
        assert builder.decode_swa_lens[:4].tolist() == [8] * 4
        assert torch.count_nonzero(builder.decode_swa_lens[4:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_swa_decode_captured_consumers_keep_member_buffers(monkeypatch):
    from dataclasses import replace

    import vllm.v1.attention.backends.mla.sparse_swa as swa

    _disable_swa_tile_scheduler(monkeypatch)
    members = _make_swa_decode_members(3, 8)
    swa.DeepseekSparseSWADecodeGroup(members)
    _, first_table = members[0]
    base = _make_swa_cm(
        first_table.block_table.gpu[:4], first_table.slot_mapping.gpu[:4]
    )
    captured_metadata = []
    for builder, table in members:
        cm = replace(
            base,
            block_table_tensor=table.block_table.gpu[:4],
            slot_mapping=table.slot_mapping.gpu[:4],
        )
        captured_metadata.append(builder.build_for_cudagraph_capture(cm))

    fields = (
        "is_valid_token",
        "token_to_req_indices",
        "decode_swa_indices",
        "decode_swa_lens",
    )
    # The runner builds metadata outside the model graph. Capture consumers
    # of those exact views, then update via the ordinary build/update path.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        snapshots = [
            [getattr(metadata, field).clone() for field in fields]
            for metadata in captured_metadata
        ]

    for actual in (2, 4, 1):
        query_cpu = torch.arange(5, dtype=torch.int32).clamp_max_(actual)
        base = replace(
            base,
            query_start_loc_cpu=query_cpu,
            query_start_loc=query_cpu.to("cuda"),
        )
        base.seq_lens.add_(1)
        cms = []
        for _, table in members:
            table.block_table.gpu.add_(10)
            table.slot_mapping.gpu.fill_(-1)
            table.slot_mapping.gpu[:actual] = 0
            cms.append(
                replace(
                    base,
                    block_table_tensor=table.block_table.gpu[:4],
                    slot_mapping=table.slot_mapping.gpu[:4],
                )
            )
        representative = members[0][0].build(0, cms[0])
        for (builder, _), cm in zip(members[1:], cms[1:], strict=True):
            builder.update_block_table(
                representative, cm.block_table_tensor, cm.slot_mapping
            )
        graph.replay()
        for snapshot, cm in zip(snapshots, cms, strict=True):
            want = _make_swa_builder().build(0, cm)
            valid, token_map, indices, lens = snapshot
            assert torch.equal(valid, want.is_valid_token)
            assert torch.equal(token_map[:actual], want.token_to_req_indices)
            assert torch.count_nonzero(token_map[actual:]) == 0
            assert torch.equal(lens, want.decode_swa_lens)
            assert torch.equal(indices[valid], want.decode_swa_indices[valid])


@pytest.mark.cpu_test
def test_grouped_swa_decode_does_not_retain_replaced_builders():
    import weakref
    from types import SimpleNamespace

    import vllm.v1.attention.backends.mla.sparse_swa as swa

    def make_member():
        builder = object.__new__(swa.DeepseekSparseSWAMetadataBuilder)
        builder.device = torch.device("cpu")
        builder.window_size = 8
        builder.block_size = 16
        builder.decode_swa_lens = torch.zeros(8, dtype=torch.int32)
        builder.decode_swa_indices = torch.zeros((8, 1, 8), dtype=torch.int32)
        builder.is_valid_token = torch.zeros(8, dtype=torch.bool)
        builder.token_to_req_indices = torch.zeros(8, dtype=torch.int32)
        table = SimpleNamespace(
            block_table=SimpleNamespace(gpu=torch.zeros((2, 4), dtype=torch.int32)),
            slot_mapping=SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int64)),
        )
        return builder, table

    members = [make_member(), make_member()]
    refs = [weakref.ref(builder) for builder, _ in members]
    with torch.inference_mode():
        group = swa.DeepseekSparseSWADecodeGroup(members)
    assert group.descriptors.shape == (2, 8)
    assert not group.descriptors.is_inference()
    group.refresh()
    del members
    assert all(ref() is None for ref in refs)


def test_grouped_swa_decode_binding_uses_each_builder_spec(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    import vllm.v1.attention.backends.mla.sparse_swa as swa
    import vllm.v1.unified_kv.config as config_mod
    import vllm.v1.worker.gpu_model_runner as runner_mod
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        model_version="deepseek_v4",
    )
    builders = []
    for builder_spec in (spec, spec, replace(spec, sliding_window=256)):
        builder = object.__new__(swa.DeepseekSparseSWAMetadataBuilder)
        builder.kv_cache_spec = builder_spec
        builder._decode_group = None
        builders.append(builder)

    def attn_group(builder):
        return SimpleNamespace(get_metadata_builder=lambda ubid: builder)

    tables = [SimpleNamespace(pcp_world_size=1, dcp_world_size=1) for _ in builders]
    runner = object.__new__(runner_mod.GPUModelRunner)
    runner.device = torch.device("cuda")
    runner.speculative_config = None
    runner.parallel_config = SimpleNamespace(use_ubatching=False)
    runner.dcp_world_size = 1
    runner.input_batch = SimpleNamespace(block_table=tables)
    runner.attn_groups = [
        [attn_group(object()), attn_group(builders[0])],
        [attn_group(builders[1]), attn_group(object())],
        [attn_group(builders[2])],
    ]
    config = SimpleNamespace(enabled=True, role="consumer")
    monkeypatch.setattr(config_mod, "get_unified_kv_config", lambda: config)
    monkeypatch.setattr(runner_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        swa,
        "DeepseekSparseSWADecodeGroup",
        lambda members: SimpleNamespace(members=members),
    )
    for speculative_config in (None, object()):
        runner.speculative_config = speculative_config
        runner._initialize_swa_decode_groups()
        assert len(runner._swa_decode_groups) == 1
        members = runner._swa_decode_groups[0].members
        assert len(members) == 2
        for index, (builder, table) in enumerate(members):
            assert builder is builders[index]
            assert table is tables[index]

    for owner, attribute, disabled_value in (
        (config, "enabled", False),
        (config, "role", "producer"),
        (runner, "device", torch.device("cpu")),
        (runner.parallel_config, "use_ubatching", True),
        (runner, "dcp_world_size", 2),
        (tables[0], "pcp_world_size", 2),
        (tables[0], "dcp_world_size", 2),
    ):
        original = getattr(owner, attribute)
        setattr(owner, attribute, disabled_value)
        runner._initialize_swa_decode_groups()
        assert not runner._swa_decode_groups
        setattr(owner, attribute, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compressor_update_block_table_matches_fresh_build():
    from vllm.models.deepseek_v4.compressor import CompressorMetadataBuilder
    from vllm.v1.attention.backend import CommonAttentionMetadata

    device = torch.device("cuda")
    num_reqs, num_blocks = 4, 8
    table_a = (torch.arange(num_reqs * num_blocks, dtype=torch.int32) % 97).reshape(
        num_reqs, num_blocks
    )
    table_b = ((table_a * 3 + 5) % 211).to(device)
    table_a = table_a.to(device)

    def make_builder():
        builder = object.__new__(CompressorMetadataBuilder)
        builder.block_size = 16
        builder.layer_names = ["c4"]
        builder.kv_cache_spec = None
        builder.device = device
        builder.token_to_req_indices = torch.zeros(64, dtype=torch.int32)
        return builder

    def make_cm(table):
        query_start_loc = torch.arange(num_reqs + 1, dtype=torch.int32)
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc,
            seq_lens=torch.tensor([64, 96, 40, 128], dtype=torch.int32),
            num_reqs=num_reqs,
            num_actual_tokens=num_reqs,
            max_query_len=1,
            max_seq_len=128,
            block_table_tensor=table,
            slot_mapping=torch.arange(num_reqs, dtype=torch.int64),
            positions=torch.zeros(num_reqs, dtype=torch.int64),
        )

    builder_a = make_builder()
    builder_b = make_builder()
    meta_a = builder_a.build(common_prefix_len=0, common_attn_metadata=make_cm(table_a))
    meta_b_fresh = builder_b.build(
        common_prefix_len=0, common_attn_metadata=make_cm(table_b)
    )
    meta_b_upd = builder_a.update_block_table(
        meta_a, table_b, torch.arange(num_reqs, dtype=torch.int64)
    )

    assert meta_b_upd.block_table is meta_b_fresh.block_table
    assert torch.equal(meta_b_upd.slot_mapping, meta_b_fresh.slot_mapping)
    assert meta_b_upd.block_size == meta_b_fresh.block_size
    assert torch.equal(
        meta_b_upd.token_to_req_indices, meta_b_fresh.token_to_req_indices
    )
