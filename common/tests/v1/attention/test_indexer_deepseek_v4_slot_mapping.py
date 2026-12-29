# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.attention.utils import create_vllm_config
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.kv_cache_interface import MLAAttentionSpec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexer_builder_deepseek_v4_compressed_slot_mapping_uses_storage_block_size():
    """Regression test: DeepseekV4 compression path must compute slot_mapping from
    compressed positions, not reuse the uncompressed common metadata mapping.
    """
    device = torch.device("cuda")

    # storage_block_size = block_size // compress_ratio = 256 // 4 = 64
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        compress_ratio=4,
    )
    vllm_config = create_vllm_config(max_model_len=1024)
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=device,
    )

    # Construct a single request where:
    # - num_computed = 240 (=> compressed_pos_start = 60)
    # - query_len = 40 (=> num_groups = 10)
    # => compressed positions are 60..69 which cross the storage block boundary at 64.
    query_start_loc = torch.tensor([0, 40], dtype=torch.int32, device=device)
    query_start_loc_cpu = query_start_loc.cpu()
    seq_lens = torch.tensor([280], dtype=torch.int32, device=device)  # 240 + 40

    # Two blocks: compressed positions 0..63 map to block 5, 64..127 map to block 7.
    block_table_tensor = torch.tensor([[5, 7]], dtype=torch.int32, device=device)

    # Dummy uncompressed slot mapping (length == uncompressed num_actual_tokens).
    slot_mapping = torch.full((40,), -123, dtype=torch.int64, device=device)

    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        num_reqs=1,
        num_actual_tokens=40,
        max_query_len=40,
        max_seq_len=280,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        causal=True,
    )

    md = builder.build(common_prefix_len=0, common_attn_metadata=common)

    # The compressed slot_mapping retains the original uncompressed size (40).
    # Only every compress_ratio-th position gets a valid slot; the rest are -1.
    assert md.slot_mapping.numel() == 40
    valid_slots = md.slot_mapping[md.slot_mapping >= 0]
    assert valid_slots.numel() == 10  # 40 tokens / compress_ratio 4

    storage_bs = kv_cache_spec.storage_block_size  # 64
    # Compressed positions 60..63 land in block 5, positions 64..69 in block 7.
    expected = torch.tensor(
        [
            5 * storage_bs + 60,
            5 * storage_bs + 61,
            5 * storage_bs + 62,
            5 * storage_bs + 63,
        ]
        + [
            7 * storage_bs + 0,
            7 * storage_bs + 1,
            7 * storage_bs + 2,
            7 * storage_bs + 3,
            7 * storage_bs + 4,
            7 * storage_bs + 5,
        ],
        dtype=torch.int64,
        device=device,
    )
    torch.testing.assert_close(valid_slots, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexer_steady_decode_refresh_shares_seq_lens_work_across_groups(
    monkeypatch,
):
    """Refreshed groups match full builds; the seq_lens-derived buffers are
    computed by the first group of the step and copied by the others."""
    import vllm.v1.attention.backends.mla.indexer as indexer
    from vllm.v1.attention.backends.utils import flush_step_work

    device = torch.device("cuda")
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        compress_ratio=4,
    )
    vllm_config = create_vllm_config(max_model_len=1024)

    def make_builder(i):
        return DeepseekV32IndexerMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=[f"layer{i}"],
            vllm_config=vllm_config,
            device=device,
        )

    num_reqs = 3
    query_start_loc = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)

    def common(seq_lens, table):
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens.cpu(),
            num_reqs=num_reqs,
            num_actual_tokens=num_reqs,
            max_query_len=1,
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=table,
            slot_mapping=torch.full((num_reqs,), -1, dtype=torch.int64, device=device),
            causal=True,
        )

    torch.manual_seed(0)
    tables = [
        torch.randint(0, 64, (num_reqs, 4), dtype=torch.int32, device=device)
        for _ in range(3)
    ]
    seq_lens = torch.tensor([99, 259, 511], dtype=torch.int32, device=device)
    builders = [make_builder(i) for i in range(3)]
    metadata = [
        b.build(common_prefix_len=0, common_attn_metadata=common(seq_lens, t))
        for b, t in zip(builders, tables)
    ]
    assert all(b.supports_steady_decode_refresh(m) for b, m in zip(builders, metadata))

    calls = []
    original = indexer.get_paged_mqa_logits_metadata

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer, "get_paged_mqa_logits_metadata", counting)
    seq_lens = seq_lens + 1
    step_objects: dict = {}
    refreshed = [
        b.refresh_steady_decode(m, common(seq_lens, t), step_objects)
        for b, m, t in zip(builders, metadata, tables)
    ]
    flush_step_work(step_objects)
    assert len(calls) == (1 if indexer.has_deep_gemm() else 0)
    references = [
        make_builder(i).build(
            common_prefix_len=0, common_attn_metadata=common(seq_lens, t)
        )
        for i, t in enumerate(tables)
    ]
    for got, want in zip(refreshed, references):
        assert torch.equal(got.slot_mapping, want.slot_mapping)
        assert torch.equal(got.decode.seq_lens, want.decode.seq_lens)
        if indexer.has_deep_gemm():
            assert torch.equal(
                got.decode.schedule_metadata, want.decode.schedule_metadata
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "next_n, use_flattening",
    [(3, True), (2, False)],
    ids=["flattened", "native"],
)
def test_indexer_steady_decode_refresh_with_drafts_matches_a_full_build(
    next_n, use_flattening
):
    """MTP decode: each request's 1 + k tokens attend to their own context
    length, flattened into one row each where the paged MQA kernel needs it
    (k = 2 outside SM100); the refresh rewrites the same buffers."""
    import vllm.v1.attention.backends.mla.indexer as indexer
    from vllm.v1.attention.backends.utils import flush_step_work

    device = torch.device("cuda")
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        compress_ratio=4,
    )
    vllm_config = create_vllm_config(max_model_len=1024)

    def make_builder():
        builder = DeepseekV32IndexerMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=["layer"],
            vllm_config=vllm_config,
            device=device,
        )
        builder.num_speculative_tokens = next_n - 1
        builder.reorder_batch_threshold += next_n - 1
        builder.use_flattening = use_flattening
        builder.offsets_buffer = torch.arange(next_n, dtype=torch.int32, device=device)
        return builder

    num_reqs = 3
    num_tokens = num_reqs * next_n
    query_start_loc = torch.arange(
        0, num_tokens + 1, next_n, dtype=torch.int32, device=device
    )

    def common(seq_lens, table):
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens.cpu(),
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=next_n,
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=table,
            slot_mapping=torch.full(
                (num_tokens,), -1, dtype=torch.int64, device=device
            ),
            causal=True,
        )

    torch.manual_seed(0)
    table = torch.randint(0, 64, (num_reqs, 4), dtype=torch.int32, device=device)
    seq_lens = torch.tensor([99, 259, 511], dtype=torch.int32, device=device)
    builder = make_builder()
    metadata = builder.build(
        common_prefix_len=0, common_attn_metadata=common(seq_lens, table)
    )
    assert builder.supports_steady_decode_refresh(metadata)

    # The step accepted one draft per request and the block table moved on,
    # both in the runner's persistent buffers.
    seq_lens += 2
    table.copy_(torch.randint(0, 64, (num_reqs, 4), dtype=torch.int32, device=device))
    step_objects: dict = {}
    got = builder.refresh_steady_decode(metadata, common(seq_lens, table), step_objects)
    flush_step_work(step_objects)
    want = make_builder().build(
        common_prefix_len=0, common_attn_metadata=common(seq_lens, table)
    )
    assert torch.equal(got.slot_mapping, want.slot_mapping)
    assert torch.equal(got.decode.seq_lens, want.decode.seq_lens)
    assert torch.equal(got.decode.block_table, want.decode.block_table)
    assert torch.equal(got.decode.decode_lens, want.decode.decode_lens)
    assert got.decode.requires_padding == want.decode.requires_padding
    if indexer.has_deep_gemm():
        assert torch.equal(got.decode.schedule_metadata, want.decode.schedule_metadata)
    # Captured graphs keep reading the first build's buffers.
    for name in ("seq_lens", "block_table", "decode_lens"):
        assert (
            getattr(got.decode, name).data_ptr()
            == getattr(metadata.decode, name).data_ptr()
        )
