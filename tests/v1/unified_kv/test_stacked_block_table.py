# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""P1 C4A group stacking: batched slot-mapping paths vs per-group baseline.

Two independent references pin the stacked path down:
- the per-group Triton kernels (``_compute_slot_mapping_kernel`` and
  ``get_compressed_slot_mapping``) launched once per group, and
- an independently-allocated ``MultiGroupBlockTable`` built without stacking.
The stacked family (shared backing buffers, one grouped kernel launch, one
bulk commit) must be bit-identical to both, and the per-group scheduler
semantics (``add_row``/``set_entries``/``move_row``/``swap_row``) must be
unchanged by the shared storage.
"""

import numpy as np
import pytest
import torch

import vllm.models.deepseek_v4.sparse_mla as sparse_mla
from vllm.models.deepseek_v4.sparse_mla import DeepseekV4FlashMLAMetadataBuilder
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
    get_compressed_slot_mapping_grouped,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.block_table import (
    MultiGroupBlockTable,
    _compute_slot_mapping_grouped_kernel,
    _compute_slot_mapping_kernel,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

BLOCK_SIZE = 64
NUM_GROUPS = 5
NUM_REQS = 4
MAX_TOKENS = 256
MAX_PAGES = 8


def _make_batch(rng: np.random.RandomState):
    """Random query layout shared by every group of a family."""
    query_lens = rng.randint(1, 12, size=NUM_REQS)
    qsl_np = np.zeros(NUM_REQS + 1, dtype=np.int32)
    qsl_np[1:] = np.cumsum(query_lens)
    num_tokens = int(qsl_np[-1])
    # Each request's queries continue an existing context, so positions are
    # offset past zero (exercises multi-page block-table lookups).
    ctx_lens = rng.randint(0, BLOCK_SIZE * MAX_PAGES // 2, size=NUM_REQS)
    positions_np = np.concatenate(
        [
            np.arange(ctx_lens[i], ctx_lens[i] + query_lens[i], dtype=np.int64)
            for i in range(NUM_REQS)
        ]
    )
    qsl = torch.from_numpy(qsl_np).cuda()
    positions = torch.from_numpy(positions_np).cuda()
    seq_lens_np = (ctx_lens + query_lens).astype(np.int32)
    seq_lens = torch.from_numpy(seq_lens_np).cuda()
    return qsl, positions, seq_lens, num_tokens


def _run_per_group_slot_mapping(block_tables, qsl, positions, num_tokens):
    outs = []
    for block_table in block_tables:
        out = torch.full((MAX_TOKENS,), -7, dtype=torch.int64, device="cuda")
        _compute_slot_mapping_kernel[(NUM_REQS + 1,)](
            num_tokens,
            MAX_TOKENS,
            qsl,
            positions,
            block_table,
            block_table.stride(0),
            BLOCK_SIZE,
            out,
            TOTAL_CP_WORLD_SIZE=1,
            TOTAL_CP_RANK=0,
            CP_KV_CACHE_INTERLEAVE_SIZE=1,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        outs.append(out)
    return outs


def test_grouped_slot_mapping_matches_per_group():
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    qsl, positions, _, num_tokens = _make_batch(rng)
    stacked = torch.randint(
        0, 4096, (NUM_GROUPS, NUM_REQS, MAX_PAGES), dtype=torch.int32, device="cuda"
    )
    per_group = _run_per_group_slot_mapping(
        [stacked[g] for g in range(NUM_GROUPS)], qsl, positions, num_tokens
    )
    grouped_out = torch.full(
        (NUM_GROUPS, MAX_TOKENS), -7, dtype=torch.int64, device="cuda"
    )
    _compute_slot_mapping_grouped_kernel[(NUM_REQS + 1, NUM_GROUPS)](
        num_tokens,
        MAX_TOKENS,
        qsl,
        positions,
        stacked,
        stacked.stride(0),
        stacked.stride(1),
        BLOCK_SIZE,
        grouped_out,
        grouped_out.stride(0),
        TOTAL_CP_WORLD_SIZE=1,
        TOTAL_CP_RANK=0,
        CP_KV_CACHE_INTERLEAVE_SIZE=1,
        PAD_ID=PAD_SLOT_ID,
        BLOCK_SIZE=1024,
    )
    for g in range(NUM_GROUPS):
        assert torch.equal(grouped_out[g], per_group[g]), f"group {g} mismatch"


def test_grouped_compressed_slot_mapping_matches_per_group():
    torch.manual_seed(0)
    rng = np.random.RandomState(1)
    qsl, _, seq_lens, num_tokens = _make_batch(rng)
    compress_ratio = 4
    storage_block_size = BLOCK_SIZE // compress_ratio
    stacked = torch.randint(
        0, 1024, (NUM_GROUPS, NUM_REQS, MAX_PAGES), dtype=torch.int32, device="cuda"
    )
    # Sprinkle remote-page sentinels (-1): the grouped kernel must clamp them
    # exactly like the host-side `block_table.clamp(min=0)` of the per-group
    # path.
    stacked.view(-1)[::7] = -1
    per_group = [
        get_compressed_slot_mapping(
            num_tokens,
            qsl,
            seq_lens,
            stacked[g].clamp(min=0),
            storage_block_size,
            compress_ratio,
            out=torch.empty(MAX_TOKENS, dtype=torch.int64, device="cuda"),
        )
        for g in range(NUM_GROUPS)
    ]
    grouped_out = get_compressed_slot_mapping_grouped(
        NUM_GROUPS,
        num_tokens,
        qsl,
        seq_lens,
        stacked,
        storage_block_size,
        compress_ratio,
        out=torch.empty(
            (NUM_GROUPS, MAX_TOKENS), dtype=torch.int64, device="cuda"
        ),
    )
    for g in range(NUM_GROUPS):
        assert torch.equal(
            grouped_out[g][:num_tokens], per_group[g]
        ), f"group {g} mismatch"
        # Invalid positions stay -1 (both fill the whole buffer up front).
        assert (grouped_out[g][num_tokens:] == -1).all()


def _make_multi_group_block_table(families):
    return MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=BLOCK_SIZE * MAX_PAGES,
        max_num_batched_tokens=MAX_TOKENS,
        pin_memory=True,
        device=torch.device("cuda"),
        block_sizes=[BLOCK_SIZE] * NUM_GROUPS,
        kernel_block_sizes=[BLOCK_SIZE] * NUM_GROUPS,
        max_num_blocks=[MAX_PAGES] * NUM_GROUPS,
        stacked_group_families=families,
    )


def _exercise_block_table_ops(mgbt: MultiGroupBlockTable):
    """Drive the per-group scheduler-facing BlockTable surface."""
    rows = [
        [[10 + g * 100, 11 + g * 100, 12 + g * 100] for g in range(NUM_GROUPS)],
        [[20 + g * 100] * 2 for g in range(NUM_GROUPS)],
    ]
    for row_idx, block_ids in enumerate(rows):
        mgbt.add_row(tuple(tuple(ids) for ids in block_ids), row_idx)
    mgbt.append_row(
        tuple([30 + g * 100] for g in range(NUM_GROUPS)), 0
    )
    mgbt.set_entries(
        1,
        tuple([0] for _ in range(NUM_GROUPS)),
        tuple([40 + g * 100] for g in range(NUM_GROUPS)),
    )
    mgbt.move_row(0, 2)
    mgbt.swap_row(1, 3)
    return mgbt


def test_stacked_multi_group_block_table_matches_standalone():
    stacked_mgbt = _exercise_block_table_ops(
        _make_multi_group_block_table([[0, 1, 2, 3, 4]])
    )
    standalone_mgbt = _exercise_block_table_ops(_make_multi_group_block_table(None))

    rng = np.random.RandomState(2)
    qsl, positions, _, num_tokens = _make_batch(rng)
    for mgbt in (stacked_mgbt, standalone_mgbt):
        mgbt.commit_block_table(NUM_REQS)
        mgbt.compute_slot_mapping(NUM_REQS, qsl, positions)
    torch.cuda.synchronize()

    for g in range(NUM_GROUPS):
        stacked_bt = stacked_mgbt.block_tables[g]
        standalone_bt = standalone_mgbt.block_tables[g]
        assert np.array_equal(
            stacked_bt.block_table.np, standalone_bt.block_table.np
        ), f"group {g} numpy block table mismatch"
        assert np.array_equal(
            stacked_bt.num_blocks_per_row, standalone_bt.num_blocks_per_row
        )
        assert torch.equal(
            stacked_bt.block_table.gpu, standalone_bt.block_table.gpu
        ), f"group {g} gpu block table mismatch"
        assert torch.equal(
            stacked_bt.slot_mapping.gpu, standalone_bt.slot_mapping.gpu
        ), f"group {g} slot mapping mismatch"


def test_stacked_family_shares_backing_storage():
    mgbt = _make_multi_group_block_table([[1, 2, 3]])
    family = mgbt.stacked_family_for(2)
    assert family is not None
    assert family.group_indices == [1, 2, 3]
    assert mgbt.stacked_family_for(0) is None
    assert mgbt.stacked_family_for(4) is None
    # All family members alias one contiguous backing buffer.
    first = mgbt.block_tables[1].block_table.gpu
    second = mgbt.block_tables[2].block_table.gpu
    assert (
        first.data_ptr() + first.numel() * first.element_size() == second.data_ptr()
    ), "family rows must be contiguous slices of one backing buffer"
    # But per-group scheduler state stays independent.
    mgbt.block_tables[1].add_row([7], 0)
    assert mgbt.block_tables[1].num_blocks_per_row[0] == 1
    assert mgbt.block_tables[2].num_blocks_per_row[0] == 0


@pytest.fixture(autouse=True)
def _reset_shared_builder_state():
    DeepseekV4FlashMLAMetadataBuilder._shared_stacked_compressed_state.clear()
    DeepseekV4FlashMLAMetadataBuilder._req_id_cache_key = None
    yield
    DeepseekV4FlashMLAMetadataBuilder._shared_stacked_compressed_state.clear()
    DeepseekV4FlashMLAMetadataBuilder._req_id_cache_key = None


def _make_stacked_builder(group_idx: int) -> DeepseekV4FlashMLAMetadataBuilder:
    builder = object.__new__(DeepseekV4FlashMLAMetadataBuilder)
    builder.layer_names = [f"model.layers.{group_idx}.self_attn"]
    builder.kv_cache_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    builder.compress_ratio = 4
    builder.topk_tokens = 1
    builder.device = torch.device("cuda")
    builder.req_id_per_token_buffer = torch.empty(
        MAX_TOKENS, dtype=torch.int32, device=builder.device
    )
    builder.compressed_slot_mapping_buffer = torch.empty(
        MAX_TOKENS, dtype=torch.int64, device=builder.device
    )
    return builder


def test_builder_stacked_compressed_slot_mapping_reuses_one_launch(
    monkeypatch: pytest.MonkeyPatch,
):
    torch.manual_seed(0)
    rng = np.random.RandomState(3)
    qsl, _, seq_lens, num_tokens = _make_batch(rng)
    stacked = torch.randint(
        0, 1024, (NUM_GROUPS, NUM_REQS, MAX_PAGES), dtype=torch.int32, device="cuda"
    )
    stacked.view(-1)[::5] = -1
    qsl_cpu = qsl.cpu()

    calls = []

    def counting_grouped(*args, **kwargs):
        calls.append(1)
        return get_compressed_slot_mapping_grouped(*args, **kwargs)

    monkeypatch.setattr(
        sparse_mla, "get_compressed_slot_mapping_grouped", counting_grouped
    )

    results = []
    for g in range(NUM_GROUPS):
        cm = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=seq_lens,
            num_reqs=NUM_REQS,
            num_actual_tokens=num_tokens,
            max_query_len=16,
            max_seq_len=BLOCK_SIZE * MAX_PAGES,
            block_table_tensor=stacked[g],
            slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
            unified_kv_stacked_block_table=stacked,
            unified_kv_stacked_group_idx=g,
            unified_kv_stacked_family_size=NUM_GROUPS,
        )
        builder = _make_stacked_builder(g)
        results.append(builder._compressed_slot_mapping(cm, num_tokens))
    assert len(calls) == 1, "one grouped launch must serve the whole family"

    per_group = [
        get_compressed_slot_mapping(
            num_tokens,
            qsl,
            seq_lens,
            stacked[g].clamp(min=0),
            BLOCK_SIZE // 4,
            4,
            out=torch.empty(MAX_TOKENS, dtype=torch.int64, device="cuda"),
        )
        for g in range(NUM_GROUPS)
    ]
    for g in range(NUM_GROUPS):
        assert torch.equal(results[g], per_group[g]), f"group {g} mismatch"

    # A stale step key (different stacked view object) must recompute.
    stale = CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens,
        num_reqs=NUM_REQS,
        num_actual_tokens=num_tokens,
        max_query_len=16,
        max_seq_len=BLOCK_SIZE * MAX_PAGES,
        block_table_tensor=stacked[0],
        slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
        unified_kv_stacked_block_table=stacked[:],  # new tensor object
        unified_kv_stacked_group_idx=0,
        unified_kv_stacked_family_size=NUM_GROUPS,
    )
    builder = _make_stacked_builder(0)
    builder._compressed_slot_mapping(stale, num_tokens)
    assert len(calls) == 2


def test_build_stacked_view_overrides_only_per_layer_fields():
    torch.manual_seed(0)
    rng = np.random.RandomState(4)
    qsl, positions, seq_lens, num_tokens = _make_batch(rng)
    stacked = torch.randint(
        0, 1024, (NUM_GROUPS, NUM_REQS, MAX_PAGES), dtype=torch.int32, device="cuda"
    )
    stacked.view(-1)[::5] = -1
    qsl_cpu = qsl.cpu()
    # Slice once: ``stacked[g]`` creates a fresh view object per evaluation.
    tables = [stacked[g] for g in range(NUM_GROUPS)]
    # The admission worker keys its LRU state by group index and patches the
    # table it is handed, so a member inheriting the representative's tensors
    # would account for one row while rewriting another.
    stacked_cpu = stacked.cpu()
    cpu_tables = [stacked_cpu[g] for g in range(NUM_GROUPS)]
    row_lens = [torch.full((NUM_REQS,), MAX_PAGES, dtype=torch.int32) for _ in tables]

    cms = []
    for g in range(NUM_GROUPS):
        cms.append(
            CommonAttentionMetadata(
                query_start_loc=qsl,
                query_start_loc_cpu=qsl_cpu,
                seq_lens=seq_lens,
                num_reqs=NUM_REQS,
                num_actual_tokens=num_tokens,
                max_query_len=16,
                max_seq_len=BLOCK_SIZE * MAX_PAGES,
                block_table_tensor=tables[g],
                slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
                positions=positions,
                unified_kv_group_idx=g,
                unified_kv_stacked_block_table=stacked,
                unified_kv_stacked_group_idx=g,
                unified_kv_stacked_family_size=NUM_GROUPS,
                unified_kv_block_table_cpu=cpu_tables[g],
                unified_kv_block_table_gpu=tables[g],
                unified_kv_block_table_row_lens=row_lens[g],
            )
        )

    rep_builder = _make_stacked_builder(0)
    template = rep_builder.build(common_prefix_len=0, common_attn_metadata=cms[0])

    refs = [
        get_compressed_slot_mapping(
            num_tokens,
            qsl,
            seq_lens,
            stacked[g].clamp(min=0),
            BLOCK_SIZE // 4,
            4,
            out=torch.empty(MAX_TOKENS, dtype=torch.int64, device="cuda"),
        )
        for g in range(NUM_GROUPS)
    ]
    assert torch.equal(template.slot_mapping, refs[0])

    for g in range(1, NUM_GROUPS):
        view = _make_stacked_builder(g).build_stacked_view(template, cms[g])
        assert view is not template
        # Per-layer fields are the member's own.
        assert view.block_table is tables[g]
        assert view.unified_kv_group_idx == g
        assert torch.equal(view.slot_mapping, refs[g])
        assert view.unified_kv_block_table_cpu is cpu_tables[g]
        assert view.unified_kv_block_table_gpu is tables[g]
        assert view.unified_kv_block_table_row_lens is row_lens[g]
        # Shared fields alias the template's objects.
        assert view.query_start_loc is template.query_start_loc
        assert view.req_id_per_token is template.req_id_per_token
        assert view.block_size == template.block_size
        assert view.topk_tokens == template.topk_tokens
