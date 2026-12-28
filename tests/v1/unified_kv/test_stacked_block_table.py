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

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.models.deepseek_v4.sparse_mla as sparse_mla
import vllm.v1.worker.block_table as block_table_module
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
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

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


def test_deferred_compressed_slot_mappings_match_per_group():
    from vllm.v1.attention.backends.mla.compressor_utils import (
        defer_compressed_slot_mapping,
    )
    from vllm.v1.attention.backends.utils import flush_step_work

    torch.manual_seed(0)
    rng = np.random.RandomState(2)
    qsl, _, seq_lens, num_tokens = _make_batch(rng)
    step_objects: dict = {}
    expected, deferred = [], []
    for group in range(NUM_GROUPS):
        compress_ratio, clamp = (4, False) if group % 2 else (128, True)
        storage_block_size = 2 if compress_ratio == 128 else BLOCK_SIZE // 4
        table = torch.randint(
            -1, 1024, (NUM_REQS + 2, MAX_PAGES), dtype=torch.int32, device="cuda"
        )[:NUM_REQS]
        expected.append(
            get_compressed_slot_mapping(
                num_tokens,
                qsl,
                seq_lens,
                table.clamp(min=0) if clamp else table,
                storage_block_size,
                compress_ratio,
                out=torch.full((MAX_TOKENS,), 5, dtype=torch.int64, device="cuda"),
            )._base
        )
        out = torch.full((MAX_TOKENS,), 9, dtype=torch.int64, device="cuda")
        view = defer_compressed_slot_mapping(
            step_objects,
            num_tokens,
            qsl,
            seq_lens,
            table,
            storage_block_size,
            compress_ratio,
            out,
            clamp=clamp,
        )
        assert view.data_ptr() == out.data_ptr() and view.shape == (num_tokens,)
        deferred.append(out)
    # Nothing runs until the step's deferred work is flushed.
    assert all((out == 9).all() for out in deferred)
    flush_step_work(step_objects)
    for group in range(NUM_GROUPS):
        assert torch.equal(deferred[group], expected[group]), f"group {group}"


def test_deferred_c128a_decode_topk_matches_per_group(monkeypatch):
    from vllm.v1.attention.backends.utils import flush_step_work

    torch.manual_seed(0)
    num_tokens, max_compressed, block_size = 6, 64, 2
    monkeypatch.setattr(
        sparse_mla,
        "split_decodes_and_prefills",
        lambda cm, decode_threshold: (num_tokens, 0, num_tokens, 0),
    )
    positions = torch.tensor(
        [5, 127, 128, 900, 4000, 8191], dtype=torch.int64, device="cuda"
    )
    token_to_req = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device="cuda")
    groups = []
    for _ in range(3):
        table = torch.randint(
            0, 500, (num_tokens + 2, 40), dtype=torch.int32, device="cuda"
        )
        slot_mapping = torch.randint(0, 9, (num_tokens,), device="cuda")
        slot_mapping[1] = -1
        groups.append((table, slot_mapping))

    def buffers():
        return (
            torch.full((16, max_compressed), 3, dtype=torch.int32, device="cuda"),
            torch.full((16,), 3, dtype=torch.int32, device="cuda"),
        )

    step_objects: dict = {}
    expected, deferred = [], []
    for table, slot_mapping in groups:
        ref_global, ref_lens = buffers()
        sparse_mla.build_c128a_topk_metadata(
            positions,
            128,
            num_tokens,
            token_to_req,
            table[:num_tokens],
            block_size,
            slot_mapping,
            ref_global,
            ref_lens,
            torch.empty((16, max_compressed), dtype=torch.int32, device="cuda"),
            max_compressed_tokens=max_compressed,
        )
        expected.append((ref_global, ref_lens))
        builder = SimpleNamespace(
            kv_cache_spec=SimpleNamespace(block_size=block_size * 128),
            compress_ratio=128,
            reorder_batch_threshold=1,
            c128a_max_compressed=max_compressed,
        )
        builder.c128a_global_decode_buffer, builder.c128a_decode_lens_buffer = buffers()
        cm = SimpleNamespace(
            positions=positions,
            block_table_tensor=table[:num_tokens],
            slot_mapping=slot_mapping,
        )
        fields = DeepseekV4FlashMLAMetadataBuilder._build_c128a_metadata(
            builder, cm, token_to_req, step_objects
        )
        assert fields["c128a_global_decode_topk_indices"].shape == (
            num_tokens,
            1,
            max_compressed,
        )
        deferred.append(
            (builder.c128a_global_decode_buffer, builder.c128a_decode_lens_buffer)
        )
    flush_step_work(step_objects)
    for (ref_global, ref_lens), (got_global, got_lens) in zip(expected, deferred):
        assert torch.equal(got_global[:num_tokens], ref_global[:num_tokens])
        assert torch.equal(got_lens[:num_tokens], ref_lens[:num_tokens])


def test_batched_row_zeroer_clears_only_the_padding_rows():
    from vllm.v1.worker.block_table import batched_row_zeroer

    tables = [
        torch.full((6, 5 + i), 7, dtype=torch.int32, device="cuda") for i in range(3)
    ]
    family = torch.full((3, 6, 4), 7, dtype=torch.int32, device="cuda")
    views = [table[:4][2:4] for table in tables] + [family[:, :4][:, 2:]]
    zero = batched_row_zeroer(views)
    zero()
    for table in [*tables, *family]:
        assert (table[2:4] == 0).all()
        assert (table[:2] == 7).all() and (table[4:] == 7).all()
    # Other views fall back to zeroing one by one.
    cpu = torch.full((4, 3), 7, dtype=torch.int32)
    batched_row_zeroer([cpu[1:3]])()
    assert cpu[1:3].eq(0).all() and cpu[0].eq(7).all() and cpu[3].eq(7).all()


def _make_multi_group_block_table(
    families, num_groups=NUM_GROUPS, kernel_block_size=BLOCK_SIZE
):
    return MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=BLOCK_SIZE * MAX_PAGES,
        max_num_batched_tokens=MAX_TOKENS,
        pin_memory=True,
        device=torch.device("cuda"),
        block_sizes=[BLOCK_SIZE] * num_groups,
        kernel_block_sizes=[kernel_block_size] * num_groups,
        max_num_blocks=[MAX_PAGES] * num_groups,
        stacked_group_families=families,
    )


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]]])
@pytest.mark.parametrize("dummy_between_steps", [False, True])
def test_runner_slot_mapping_padding_across_batch_sizes(families, dummy_between_steps):
    mgbt = _make_multi_group_block_table(families)
    block_ids = np.arange(1, NUM_GROUPS * NUM_REQS * MAX_PAGES + 1).reshape(
        NUM_GROUPS, NUM_REQS, MAX_PAGES
    )
    for row in range(NUM_REQS):
        mgbt.add_row(tuple(block_ids[:, row].tolist()), row)
    mgbt.commit_block_table(NUM_REQS)
    for table in mgbt.block_tables:
        table.slot_mapping.gpu.fill_(-7)
    addresses = [table.slot_mapping.gpu.data_ptr() for table in mgbt.block_tables]
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(block_table=mgbt),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=None, layer_names=[f"layer{g}"])
                for g in range(NUM_GROUPS)
            ]
        ),
    )
    for step, num_reqs in enumerate((4, 1, 3, 2, 4)):
        if step and dummy_between_steps:
            for table in mgbt.block_tables:
                table.slot_mapping.gpu.fill_(-1)
        positions_cpu = [BLOCK_SIZE * (row + 1) + step - 1 for row in range(num_reqs)]
        positions = torch.tensor(positions_cpu, dtype=torch.int64, device="cuda")
        qsl = torch.arange(num_reqs + 1, dtype=torch.int32, device="cuda")
        mgbt.compute_slot_mapping(num_reqs, qsl, positions)
        by_group, by_layer = GPUModelRunner._get_slot_mappings(
            runner, 2 * num_reqs, num_reqs, num_reqs
        )
        for g, table in enumerate(mgbt.block_tables):
            expected = torch.full((MAX_TOKENS,), PAD_SLOT_ID, dtype=torch.int64)
            for row, pos in enumerate(positions_cpu):
                expected[row] = (
                    int(block_ids[g, row, pos // BLOCK_SIZE]) * BLOCK_SIZE
                    + pos % BLOCK_SIZE
                )
            assert torch.equal(table.slot_mapping.gpu.cpu(), expected)
            assert by_group[g].data_ptr() == addresses[g]
            assert by_layer[f"layer{g}"] is by_group[g]
            assert torch.equal(by_group[g].cpu(), expected[: 2 * num_reqs])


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


def _make_mixed_block_tables(block_sizes, families=None, interleave=1):
    mgbt = MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=4096,
        max_num_batched_tokens=2305,
        pin_memory=True,
        device=torch.device("cuda"),
        block_sizes=block_sizes,
        kernel_block_sizes=block_sizes,
        max_num_blocks=[4096 // size for size in block_sizes],
        cp_kv_cache_interleave_size=interleave,
        stacked_group_families=families,
    )
    for group_idx, table in enumerate(mgbt.block_tables):
        for row in range(NUM_REQS):
            table.add_row(
                (
                    (group_idx + 1) * 1_000_000
                    + row * 1000
                    + np.arange(table.max_num_blocks_per_req)
                ).tolist(),
                row,
            )
        table.slot_mapping.gpu.fill_(-7)
    mgbt.commit_block_table(NUM_REQS)
    return mgbt


def _cpu_slot_mapping(table, query_start_loc, positions):
    expected = np.full(table.max_num_batched_tokens, PAD_SLOT_ID, dtype=np.int64)
    world_size = table.pcp_world_size * table.dcp_world_size
    rank = table.pcp_rank * table.dcp_world_size + table.dcp_rank
    interleave = table.cp_kv_cache_interleave_size
    for row, (start, end) in enumerate(
        zip(query_start_loc[:-1], query_start_loc[1:], strict=True)
    ):
        for token_idx in range(int(start), int(end)):
            pos = int(positions[token_idx])
            if (pos // interleave) % world_size != rank:
                continue
            # Remove chunks belonging to other ranks before locating the page.
            local_pos = (pos // (world_size * interleave)) * interleave
            local_pos += pos % interleave
            column, offset = divmod(local_pos, table.block_size)
            expected[token_idx] = (
                int(table.block_table.np[row, column]) * table.block_size + offset
            )
    return torch.from_numpy(expected)


def _count_slot_mapping_launches(monkeypatch, kernel_name):
    kernel = getattr(block_table_module, kernel_name)
    calls = []

    class CountingKernel:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def counting_launch(*args, **kwargs):
                calls.append(grid)
                return launch(*args, **kwargs)

            return counting_launch

    monkeypatch.setattr(block_table_module, kernel_name, CountingKernel())
    return calls


@pytest.mark.parametrize(
    "block_sizes,families",
    [
        pytest.param(
            [16, 16, 64, 256, 64, 64, 16],
            [[0, 1], [4, 5]],
            id="separated-families-and-singletons",
        ),
        pytest.param(
            [64] * 21 + [16, 64, 256] * 7,
            [list(range(21))],
            id="42-groups",
        ),
    ],
)
@pytest.mark.parametrize(
    "pcp_size,pcp_rank,dcp_size,dcp_rank,interleave",
    [
        (1, 0, 1, 0, 1),
        (1, 0, 2, 0, 1),
        (1, 0, 2, 1, 4),
        (2, 1, 1, 0, 16),
        (2, 0, 2, 0, 1),
        (2, 1, 2, 0, 4),
        (1, 0, 4, 3, 16),
    ],
)
def test_all_groups_slot_mapping_matches_cpu_across_batches(
    monkeypatch,
    block_sizes,
    families,
    pcp_size,
    pcp_rank,
    dcp_size,
    dcp_rank,
    interleave,
):
    monkeypatch.setattr(
        block_table_module,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=pcp_size, rank_in_group=pcp_rank),
    )
    monkeypatch.setattr(
        block_table_module,
        "get_dcp_group",
        lambda: SimpleNamespace(world_size=dcp_size, rank_in_group=dcp_rank),
    )
    mgbt = _make_mixed_block_tables(block_sizes, families, interleave)
    addresses = [
        (
            table.block_table.cpu.data_ptr(),
            table.block_table.gpu.data_ptr(),
            table.slot_mapping.gpu.data_ptr(),
        )
        for table in mgbt.block_tables
    ]
    calls = _count_slot_mapping_launches(
        monkeypatch, "_compute_slot_mapping_all_groups_kernel"
    )
    metadata = mgbt._slot_mapping_metadata
    assert metadata is not None
    metadata_address = metadata.gpu.data_ptr()
    batches = ([1100, 7, 16, 5], [1], [0, 13, 9], [], [3, 4, 5, 6])
    for step, lengths in enumerate(batches):
        qsl_cpu = np.asarray([0, *np.cumsum(lengths)], dtype=np.int32)
        starts = [15, 61, 253, 1023]
        positions_cpu = np.asarray(
            [
                pos
                for row, length in enumerate(lengths)
                for pos in range(starts[row] + step, starts[row] + step + length)
            ],
            dtype=np.int64,
        )
        qsl = torch.from_numpy(qsl_cpu).cuda()
        positions = torch.from_numpy(positions_cpu).cuda()
        mgbt.compute_slot_mapping(len(lengths), qsl, positions)
        assert len(calls) == step + 1
        assert calls[-1] == (len(lengths) + 1, len(block_sizes))
        for group_idx, table in enumerate(mgbt.block_tables):
            assert torch.equal(
                table.slot_mapping.gpu.cpu(),
                _cpu_slot_mapping(table, qsl_cpu, positions_cpu),
            ), f"group {group_idx}, step {step}"
            assert (
                table.block_table.cpu.data_ptr(),
                table.block_table.gpu.data_ptr(),
                table.slot_mapping.gpu.data_ptr(),
            ) == addresses[group_idx]
        assert metadata.gpu.data_ptr() == metadata_address


def test_all_groups_slot_mapping_refreshes_addresses_and_cp():
    mgbt = _make_mixed_block_tables([16, 64, 256])
    metadata = mgbt._slot_mapping_metadata
    assert metadata is not None
    metadata_address = metadata.gpu.data_ptr()
    torch.cuda.synchronize()
    old_outputs = [table.slot_mapping.gpu for table in mgbt.block_tables]
    old_tables = [table.block_table.gpu for table in mgbt.block_tables]
    for table in mgbt.block_tables:
        table.pcp_world_size = 2
        table.pcp_rank = 1
        table.dcp_world_size = 2
        table.dcp_rank = 0
        table.cp_kv_cache_interleave_size = 4
        cols = table.max_num_blocks_per_req
        backing = torch.empty((NUM_REQS, cols + 5), dtype=torch.int32, device="cuda")
        table.block_table.gpu = backing[:, :cols]
        table.block_table.np += 500
        table.slot_mapping.gpu = torch.full_like(table.slot_mapping.gpu, -9)
    # Simulate lost metadata contents after sleep, then rebuild in place.
    metadata.gpu.zero_()
    mgbt.refresh_slot_mapping_metadata()
    assert metadata.gpu.data_ptr() == metadata_address
    mgbt.commit_block_table(NUM_REQS)
    qsl_cpu = np.array([0, 17, 29], dtype=np.int32)
    positions_cpu = np.concatenate((np.arange(55, 72), np.arange(251, 263)))
    mgbt.compute_slot_mapping(
        2, torch.from_numpy(qsl_cpu).cuda(), torch.from_numpy(positions_cpu).cuda()
    )
    for group_idx, table in enumerate(mgbt.block_tables):
        assert table.block_table.gpu.data_ptr() != old_tables[group_idx].data_ptr()
        assert table.slot_mapping.gpu.data_ptr() != old_outputs[group_idx].data_ptr()
        assert (old_outputs[group_idx] == -7).all()
        assert torch.equal(
            table.slot_mapping.gpu.cpu(),
            _cpu_slot_mapping(table, qsl_cpu, positions_cpu),
        )


def test_all_groups_slot_mapping_rejects_mixed_cp_parameters():
    mgbt = _make_mixed_block_tables([16, 64])
    mgbt.block_tables[1].dcp_world_size = 2
    with pytest.raises(ValueError, match="share CP parameters"):
        mgbt.refresh_slot_mapping_metadata()


def test_all_groups_slot_mapping_prewarm_launches_once(monkeypatch):
    mgbt = _make_mixed_block_tables([16, 16, 64, 256], [[0, 1]])
    calls = _count_slot_mapping_launches(
        monkeypatch, "_compute_slot_mapping_all_groups_kernel"
    )
    sync_calls = []
    stream = torch.cuda.current_stream()

    class CountingStream:
        def synchronize(self):
            sync_calls.append(1)
            stream.synchronize()

        def __getattr__(self, name):
            return getattr(stream, name)

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: CountingStream()
    )
    mgbt.prewarm_compute_slot_mapping()
    assert calls == [(2, 4)]
    assert sync_calls == [1]


@pytest.mark.parametrize("num_groups", [0, 1])
def test_all_groups_slot_mapping_empty_and_single_group(monkeypatch, num_groups):
    mgbt = _make_mixed_block_tables([64] * num_groups)
    all_group_calls = _count_slot_mapping_launches(
        monkeypatch, "_compute_slot_mapping_all_groups_kernel"
    )
    single_group_calls = _count_slot_mapping_launches(
        monkeypatch, "_compute_slot_mapping_kernel"
    )
    qsl_cpu = np.array([0, 3], dtype=np.int32)
    positions_cpu = np.array([63, 64, 65], dtype=np.int64)
    mgbt.compute_slot_mapping(
        1, torch.from_numpy(qsl_cpu).cuda(), torch.from_numpy(positions_cpu).cuda()
    )
    assert all_group_calls == []
    assert single_group_calls == ([(2,)] if num_groups else [])
    assert mgbt._slot_mapping_metadata is None
    if num_groups:
        table = mgbt.block_tables[0]
        assert torch.equal(
            table.slot_mapping.gpu.cpu(),
            _cpu_slot_mapping(table, qsl_cpu, positions_cpu),
        )
    mgbt.prewarm_compute_slot_mapping()
    assert all_group_calls == []
    assert len(single_group_calls) == 2 * num_groups


@pytest.fixture
def h2d_copy_calls(monkeypatch):
    calls = []
    original_copy = torch.Tensor.copy_

    def counted_copy(dst, src, *args, **kwargs):
        if dst.device.type == "cuda" and src.device.type == "cpu":
            calls.append(tuple(dst.shape))
        return original_copy(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counted_copy)
    return calls


def _seed_commit_tables(mgbt, incremental):
    for g, table in enumerate(mgbt.block_tables):
        table.set_incremental_commit(incremental)
        for row in range(NUM_REQS):
            table.add_row([100 * g + 10 * row + c + 1 for c in range(3)], row)
    mgbt.commit_block_table(NUM_REQS)
    torch.cuda.synchronize()


def _assert_commit_matches_reference(actual, reference, num_reqs=NUM_REQS):
    for table, ref in zip(actual.block_tables, reference.block_tables):
        assert np.array_equal(table.block_table.np, ref.block_table.np)
        assert np.array_equal(table.num_blocks_per_row, ref.num_blocks_per_row)
        assert torch.equal(
            table.block_table.gpu[:num_reqs], ref.block_table.gpu[:num_reqs]
        )


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]], [[1, 2, 3]]])
def test_incremental_no_changes_means_no_copy(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    addresses = [
        (table.block_table.cpu.data_ptr(), table.block_table.gpu.data_ptr())
        for table in mgbt.block_tables
    ]
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    mgbt.commit_block_table(0)
    mgbt.commit_block_table(2)
    assert h2d_copy_calls == []
    assert addresses == [
        (table.block_table.cpu.data_ptr(), table.block_table.gpu.data_ptr())
        for table in mgbt.block_tables
    ]


@pytest.mark.parametrize("families", [None, [[1, 2, 3]]])
def test_commit_copies_rows_predicts_group_copies(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    assert not mgbt.commit_copies_rows(None, NUM_REQS)
    mgbt[1].add_row([901], 0)
    assert mgbt.commit_copies_rows({1}, NUM_REQS)
    # A stacked family copies every member's rows together.
    assert mgbt.commit_copies_rows({2}, NUM_REQS) is (families is not None)
    assert not mgbt.commit_copies_rows({0, 4}, NUM_REQS)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls
    assert not mgbt.commit_copies_rows(None, NUM_REQS)
    # Dirty padding rows at or past num_reqs are not copied.
    mgbt[0].mark_dirty(2, NUM_REQS)
    assert not mgbt.commit_copies_rows({0}, 2)
    assert mgbt.commit_copies_rows({0}, NUM_REQS)
    mgbt[4].set_incremental_commit(False)
    assert mgbt.commit_copies_rows({4}, 1)
    assert not mgbt.commit_copies_rows({4}, 0)


@pytest.mark.parametrize(
    ("families", "expected_uploads"),
    [
        (None, [(2, 1), (2, 2), (2, 1), (2, 1), (2, 1)]),
        ([[0, 1, 2, 3, 4]], [(2, 6)]),
        ([[1, 2, 3]], [(2, 4), (2, 1), (2, 1)]),
    ],
)
def test_appended_cells_upload_without_row_copy(
    families, expected_uploads, h2d_copy_calls
):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    mgbt[1].append_row([901], 0)
    mgbt.append_row(tuple([900 + g] for g in range(NUM_GROUPS)), 2)
    assert not mgbt.commit_copies_rows(None, NUM_REQS)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == expected_uploads
    for g, table in enumerate(mgbt.block_tables):
        assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)
        assert table.block_table.gpu[2, 3].item() == 900 + g
    assert mgbt[1].block_table.gpu[0, 3].item() == 901
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]], [[1, 2, 3]]])
def test_incremental_batched_mutations_match_full_commit(families):
    actual = _make_multi_group_block_table(families)
    reference = _make_multi_group_block_table(None)
    _seed_commit_tables(actual, True)
    _seed_commit_tables(reference, False)

    def append(row, base):
        return lambda bt: bt.append_row(
            tuple([base + g] for g in range(NUM_GROUPS)), row
        )

    batches = [
        [append(1, 900), append(3, 910), lambda bt: bt.move_row(3, 1)],
        [append(0, 920), lambda bt: bt.swap_row(0, 2), append(2, 930)],
        [append(1, 940), lambda bt: bt.clear_row(1), append(1, 950)],
        [
            append(3, 960),
            lambda bt: bt.add_row(tuple([970 + g] for g in range(NUM_GROUPS)), 3),
            append(3, 980),
        ],
        [append(0, 990), lambda bt: bt[2].append_row([999], 0), append(2, 1000)],
    ]
    for batch in batches:
        for operation in batch:
            operation(actual)
            operation(reference)
        actual.commit_block_table(2)
        reference.commit_block_table(2)
        actual.commit_block_table(NUM_REQS)
        reference.commit_block_table(NUM_REQS)
        torch.cuda.synchronize()
        _assert_commit_matches_reference(actual, reference)


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("delayed", ["patch", "commit"])
def test_appended_cells_commit_under_inflight_native_patch(stacked, delayed):
    """A native patch still in flight on its own stream needs no retire.

    ``patch`` lands the patch after the appended-cell upload, ``commit`` lands
    the upload, snapshotted before the host patch, after it.
    """
    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if cpp is None:
        pytest.skip("native extension not available")
    mgbt = _make_multi_group_block_table([[0, 1, 2, 3, 4]] if stacked else None)
    _seed_commit_tables(mgbt, True)
    table = mgbt[2]
    worker_stream = torch.cuda.Stream()

    def patch():
        cpp.apply_remap_patches(
            table_cpu=table.block_table.cpu,
            table_gpu=table.block_table.gpu,
            row_lens=torch.from_numpy(table.num_blocks_per_row).to(torch.int64),
            rows=torch.tensor([1, 1], dtype=torch.int64),
            cols=torch.tensor([0, 1], dtype=torch.int64),
            vals=torch.tensor([-1, 876], dtype=torch.int64),
            stream=worker_stream.cuda_stream,
        )

    def append_and_commit():
        mgbt.append_row(tuple([900 + g] for g in range(NUM_GROUPS)), 1)
        assert not mgbt.commit_copies_rows(None, NUM_REQS)
        mgbt.commit_block_table(NUM_REQS)

    if delayed == "patch":
        with torch.cuda.stream(worker_stream):
            torch.cuda._sleep(100_000_000)
        patch()
        append_and_commit()
    else:
        torch.cuda._sleep(100_000_000)
        append_and_commit()
        patch()
    torch.cuda.synchronize()
    for member in mgbt.block_tables:
        assert torch.equal(member.block_table.gpu.cpu(), member.block_table.cpu)
    assert table.block_table.gpu[1, :4].tolist() == [-1, 876, 213, 902]


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]], [[1, 2, 3]]])
def test_incremental_mutations_match_full_commit(families):
    actual = _make_multi_group_block_table(families)
    reference = _make_multi_group_block_table(None)
    _seed_commit_tables(actual, True)
    _seed_commit_tables(reference, False)
    operations = [
        lambda bt: bt.append_row(tuple([900 + g] for g in range(NUM_GROUPS)), 1),
        lambda bt: bt.clear_row(0),
        lambda bt: bt.add_row(tuple([800 + g] for g in range(NUM_GROUPS)), 0),
        lambda bt: bt.move_row(1, 2),
        lambda bt: bt.swap_row(0, 3),
        lambda bt: bt[2].set_entries(1, [0], [-1]),
        lambda bt: bt[4].add_row([], 0),
        lambda bt: bt[4].move_row(0, 2),
        lambda bt: bt[1].swap_row(1, 1),
        lambda bt: bt.clear(),
    ]
    for operation in operations:
        operation(actual)
        operation(reference)
        actual.commit_block_table(NUM_REQS)
        reference.commit_block_table(NUM_REQS)
        torch.cuda.synchronize()
        _assert_commit_matches_reference(actual, reference)


@pytest.mark.parametrize("stacked", [False, True])
def test_incremental_prefix_commit_retains_dirty_tail(stacked, h2d_copy_calls):
    families = [[0, 1, 2, 3, 4]] if stacked else None
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    table = mgbt[1]
    table.add_row([77], 0)
    table.add_row([88], 3)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(2)
    expected_shape = (NUM_GROUPS, 2, MAX_PAGES) if stacked else (2, MAX_PAGES)
    assert h2d_copy_calls == [expected_shape]
    assert (table._dirty_start, table._dirty_end) == (2, 4)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(2)
    assert h2d_copy_calls == []
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == [expected_shape]
    for member in mgbt.block_tables:
        assert torch.equal(member.block_table.gpu.cpu(), member.block_table.cpu)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []


def test_incremental_family_merges_member_ranges_once(h2d_copy_calls):
    num_groups = 21
    mgbt = _make_multi_group_block_table([list(range(num_groups))], num_groups)
    _seed_commit_tables(mgbt, True)
    mgbt[2].add_row([711], 1)
    mgbt[19].add_row([912], 2)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == [(num_groups, 2, MAX_PAGES)]
    for g, table in enumerate(mgbt.block_tables):
        assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)
        assert table.block_table.gpu[0, 0].item() == 100 * g + 1
    assert mgbt[2].block_table.gpu[1, 0].item() == 711
    assert mgbt[19].block_table.gpu[2, 0].item() == 912
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []


def test_incremental_family_appends_upload_once(h2d_copy_calls):
    num_groups = 21
    mgbt = _make_multi_group_block_table([list(range(num_groups))], num_groups)
    _seed_commit_tables(mgbt, True)
    mgbt[2].append_row([711], 1)
    mgbt[19].append_row([912], 2)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == [(2, 2)]
    for table in mgbt.block_tables:
        assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)
    assert mgbt[2].block_table.gpu[1, 3].item() == 711
    assert mgbt[19].block_table.gpu[2, 3].item() == 912


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]]])
def test_incremental_cpu_only_hybrid_patch_is_uploaded(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families, kernel_block_size=BLOCK_SIZE // 2)
    _seed_commit_tables(mgbt, True)
    h2d_copy_calls.clear()
    mgbt[1].set_entries(2, [1], [87])
    assert h2d_copy_calls == []
    assert mgbt[1].block_table.gpu[2, 2].item() != 174
    mgbt.commit_block_table(NUM_REQS)
    assert len(h2d_copy_calls) == 1
    assert torch.equal(mgbt[1].block_table.gpu.cpu(), mgbt[1].block_table.cpu)
    assert mgbt[1].block_table.gpu[2, 2:4].tolist() == [174, 175]


def test_incremental_immediate_prefix_patch_keeps_earlier_dirty_tail(h2d_copy_calls):
    mgbt = _make_multi_group_block_table(None)
    _seed_commit_tables(mgbt, True)
    table = mgbt[0]
    table.clear_row(1)
    table.add_row([700], 1)
    table.set_entries(1, [0], [701])
    assert table.block_table.gpu[1, 1].item() != 0
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == [(1, MAX_PAGES)]
    assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)
    h2d_copy_calls.clear()
    table.set_entries(1, [0], [702])
    assert h2d_copy_calls == [(1,)]
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []


def test_incremental_clear_preserves_lengths_and_clears_dirty_state(h2d_copy_calls):
    mgbt = _make_multi_group_block_table([[0, 1, 2, 3, 4]])
    _seed_commit_tables(mgbt, True)
    mgbt[0].append_row([70], 0)
    lengths = [table.num_blocks_per_row.copy() for table in mgbt.block_tables]
    mgbt.clear()
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []
    for table, expected in zip(mgbt.block_tables, lengths):
        assert np.array_equal(table.num_blocks_per_row, expected)
        assert not torch.count_nonzero(table.block_table.gpu).item()
        assert not torch.count_nonzero(table.block_table.cpu).item()


@pytest.mark.parametrize("stacked", [False, True])
def test_incremental_native_dual_write_needs_no_commit(stacked, h2d_copy_calls):
    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if cpp is None:
        pytest.skip("native extension not available")
    mgbt = _make_multi_group_block_table([[0, 1, 2, 3, 4]] if stacked else None)
    _seed_commit_tables(mgbt, True)
    table = mgbt[2]
    worker_stream = torch.cuda.Stream()
    cpp.apply_remap_patches(
        table_cpu=table.block_table.cpu,
        table_gpu=table.block_table.gpu,
        row_lens=torch.from_numpy(table.num_blocks_per_row).to(torch.int64),
        rows=torch.tensor([1, 1], dtype=torch.int64),
        cols=torch.tensor([0, 1], dtype=torch.int64),
        vals=torch.tensor([-1, 876], dtype=torch.int64),
        stream=worker_stream.cuda_stream,
    )
    # Model the existing step-boundary drain, not an added production sync.
    worker_stream.synchronize()
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []
    assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)
    assert table.block_table.gpu[1, :2].tolist() == [-1, 876]


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]]])
def test_incremental_unaudited_group_keeps_full_copy(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    mgbt[2].set_incremental_commit(False)
    mgbt[2].set_entries(0, [0], [-1])
    mgbt[2].block_table.gpu.clamp_(min=0)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    shape = (NUM_GROUPS, NUM_REQS, MAX_PAGES) if families else (NUM_REQS, MAX_PAGES)
    assert h2d_copy_calls == [shape]
    assert mgbt[2].block_table.gpu[0, 0].item() == -1
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == [shape]


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]]])
def test_incremental_snapshot_restore_invalidates_rows(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    saved = []
    for table in mgbt.block_tables:
        table.block_table.gpu[2:].zero_()
        table.mark_dirty(2, NUM_REQS)
        saved.append((table.block_table.gpu.clone(), table.block_table.cpu.clone()))
    mgbt.clear()
    for table, (saved_gpu, saved_cpu) in zip(mgbt.block_tables, saved):
        table.block_table.gpu.copy_(saved_gpu)
        table.block_table.cpu.copy_(saved_cpu)
        table.mark_dirty()
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert len(h2d_copy_calls) == (1 if families else NUM_GROUPS)
    for table in mgbt.block_tables:
        assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)


class _PaddingOnlyBuilder:
    supports_stacked_family_build = True
    supports_update_block_table = False

    def build(self, common_prefix_len, common_attn_metadata):
        return common_attn_metadata

    def build_stacked_view(self, template, common_attn_metadata):
        return common_attn_metadata


def _make_padding_runner(mgbt):
    req_ids = [f"req-{row}" for row in range(NUM_REQS)]
    builder = _PaddingOnlyBuilder()
    input_batch = SimpleNamespace(
        block_table=mgbt,
        req_ids=req_ids,
        req_id_to_index=dict(zip(req_ids, range(NUM_REQS))),
        num_computed_tokens_cpu_tensor=torch.ones(NUM_REQS, dtype=torch.int32),
        num_prompt_tokens_cpu_tensor=torch.ones(NUM_REQS, dtype=torch.int32),
        num_prompt_tokens=np.ones(NUM_REQS, dtype=np.int32),
        num_computed_tokens_cpu=np.ones(NUM_REQS, dtype=np.int32),
    )
    runner = SimpleNamespace(
        input_batch=input_batch,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=None) for _ in range(NUM_GROUPS)
            ]
        ),
        attn_groups=[
            [
                SimpleNamespace(
                    layer_names=[f"layer-{g}"],
                    get_metadata_builder=lambda _: builder,
                )
            ]
            for g in range(NUM_GROUPS)
        ],
        device=torch.device("cuda"),
        optimistic_seq_lens_cpu=torch.ones(NUM_REQS, dtype=torch.int32),
        query_start_loc=SimpleNamespace(
            gpu=torch.arange(NUM_REQS + 1, dtype=torch.int32, device="cuda"),
            cpu=torch.arange(NUM_REQS + 1, dtype=torch.int32),
        ),
        seq_lens=torch.ones(NUM_REQS, dtype=torch.int32, device="cuda"),
        positions=torch.zeros(NUM_REQS, dtype=torch.int64, device="cuda"),
        routed_experts_initialized=False,
        use_async_spec_decode=False,
        speculative_config=None,
        is_mm_prefix_lm=False,
        model_config=SimpleNamespace(rswa_window=None),
        requests={req_id: SimpleNamespace(request_generation=0) for req_id in req_ids},
        dcp_world_size=1,
        _get_unified_kv_worker_lru=lambda: None,
        _get_unified_kv_token_buffer=lambda: None,
        _get_encoder_seq_lens=lambda *args, **kwargs: (None, None),
    )
    return runner


@pytest.mark.parametrize("families", [None, [[0, 1, 2, 3, 4]]])
def test_incremental_runner_padding_restores_on_next_prefix(families, h2d_copy_calls):
    mgbt = _make_multi_group_block_table(families)
    _seed_commit_tables(mgbt, True)
    runner = _make_padding_runner(mgbt)
    h2d_copy_calls.clear()
    GPUModelRunner._build_attention_metadata(
        runner,
        num_tokens=1,
        num_reqs=1,
        max_query_len=1,
        num_tokens_padded=NUM_REQS,
        num_reqs_padded=NUM_REQS,
        slot_mappings={
            g: table.slot_mapping.gpu for g, table in enumerate(mgbt.block_tables)
        },
    )
    assert h2d_copy_calls == []
    for table in mgbt.block_tables:
        assert not torch.count_nonzero(table.block_table.gpu[1:]).item()
        assert torch.count_nonzero(table.block_table.cpu[1:]).item()
    mgbt.commit_block_table(1)
    assert h2d_copy_calls == []
    mgbt.commit_block_table(3)
    assert len(h2d_copy_calls) == (1 if families else NUM_GROUPS)
    for table in mgbt.block_tables:
        assert torch.equal(table.block_table.gpu[:3].cpu(), table.block_table.cpu[:3])
        assert not torch.count_nonzero(table.block_table.gpu[3:]).item()
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert len(h2d_copy_calls) == (1 if families else NUM_GROUPS)
    for table in mgbt.block_tables:
        assert torch.equal(table.block_table.gpu.cpu(), table.block_table.cpu)


@pytest.mark.parametrize(
    "mode",
    [
        "consumer",
        "auto-consumer",
        "auto-both",
        "producer",
        "disabled",
        "spec",
        "ubatch",
        "no-drain",
    ],
)
def test_incremental_runner_enables_only_audited_consumers(monkeypatch, mode):
    from vllm.models.deepseek_v4.compressor import CompressorMetadataBuilder
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
    )

    class UnreviewedBuilder(DeepseekV4FlashMLAMetadataBuilder):
        pass

    mgbt = _make_multi_group_block_table(None)
    main = object.__new__(DeepseekV4FlashMLAMetadataBuilder)
    swa = object.__new__(DeepseekSparseSWAMetadataBuilder)
    compressor = object.__new__(CompressorMetadataBuilder)
    unreviewed = object.__new__(UnreviewedBuilder)
    builders = [[main], [swa], [compressor], [unreviewed], [main, compressor]]
    runner = _incremental_commit_runner(monkeypatch, mode, mgbt, builders)
    GPUModelRunner._configure_incremental_block_table_commit(runner)
    enabled = mode in ("consumer", "auto-consumer")
    assert [table.incremental_commit for table in mgbt.block_tables] == [
        enabled,
        enabled,
        False,
        False,
        False,
    ]
    mgbt[0].use_hybrid_blocks = True
    GPUModelRunner._configure_incremental_block_table_commit(runner)
    assert not mgbt[0].incremental_commit


def test_incremental_runner_enables_dsv32_consumers(monkeypatch):
    from vllm.models.deepseek_v4.compressor import CompressorMetadataBuilder
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseMetadataBuilder,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )

    def indexer(compress_ratio):
        builder = object.__new__(DeepseekV32IndexerMetadataBuilder)
        builder.compress_ratio = compress_ratio
        return builder

    mgbt = _make_multi_group_block_table(None)
    sparse_mla = object.__new__(FlashMLASparseMetadataBuilder)
    compressor = object.__new__(CompressorMetadataBuilder)
    builders = [
        [indexer(1)],
        [sparse_mla],
        [sparse_mla],
        [indexer(4)],
        [sparse_mla, compressor],
    ]
    runner = _incremental_commit_runner(monkeypatch, "consumer", mgbt, builders)
    GPUModelRunner._configure_incremental_block_table_commit(runner)
    assert [table.incremental_commit for table in mgbt.block_tables] == [
        True,
        True,
        True,
        False,
        False,
    ]
    # A steady decode step's padding rows do not count as copied rows, so the
    # deferred writeback retirement before the commit is skipped.
    mgbt.commit_block_table(NUM_REQS)
    for table in mgbt.block_tables[:3]:
        table.mark_dirty(NUM_REQS - 1, NUM_REQS)
    assert not mgbt.commit_copies_rows({0, 1, 2}, NUM_REQS - 1)
    assert mgbt.commit_copies_rows({3}, NUM_REQS - 1)


def _incremental_commit_runner(monkeypatch, mode, mgbt, builders):
    config = SimpleNamespace(
        split_attention_enabled=mode not in ("disabled", "producer"),
        role=(
            "auto" if mode.startswith("auto-")
            else "producer" if mode == "producer" else "consumer"
        ),
    )
    monkeypatch.setattr(
        "vllm.v1.unified_kv.config.get_unified_kv_config", lambda: config
    )
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(block_table=mgbt),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                is_kv_consumer=True, is_kv_producer=mode == "auto-both"
            )
        ),
        device=torch.device("cuda"),
        _unified_kv_drain_at_step_start=mode != "no-drain",
        speculative_config=object() if mode == "spec" else None,
        parallel_config=SimpleNamespace(use_ubatching=mode == "ubatch"),
        attn_groups=[
            [SimpleNamespace(metadata_builders=group)] for group in builders
        ],
    )
    return runner


def test_incremental_prewarm_loads_strided_family_copy(h2d_copy_calls):
    mgbt = _make_multi_group_block_table([list(range(NUM_GROUPS))])
    _seed_commit_tables(mgbt, True)
    expected = [table.block_table.gpu.clone() for table in mgbt.block_tables]
    h2d_copy_calls.clear()
    mgbt.prewarm_compute_slot_mapping()
    assert h2d_copy_calls == [(NUM_GROUPS, 1, MAX_PAGES), (2, 1)]
    for table, values in zip(mgbt.block_tables, expected):
        assert torch.equal(table.block_table.gpu, values)
    h2d_copy_calls.clear()
    mgbt.commit_block_table(NUM_REQS)
    assert h2d_copy_calls == []


def test_stage_pruned_inactive_groups_and_vectorized_stacked_rows():
    mgbt = MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=BLOCK_SIZE * MAX_PAGES,
        max_num_batched_tokens=MAX_TOKENS,
        pin_memory=True,
        device=torch.device("cuda"),
        block_sizes=[BLOCK_SIZE] * 6,
        kernel_block_sizes=[BLOCK_SIZE] * 6,
        max_num_blocks=[MAX_PAGES] * 6,
        stacked_group_families=[[1, 2, 3]],
        inactive_groups={4, 5},
    )
    assert mgbt[4].is_inactive and mgbt[5].is_inactive
    assert mgbt[4].block_table.gpu.shape == (1, 1)
    assert len(mgbt._active_slot_tables) == 4
    mgbt.add_row(([10, 11], [20, 21], [30, 31], [40, 41], [99, 98], [97, 96]), 0)
    mgbt.append_row(([12], [22], [32], [42], [95], [94]), 0)
    assert mgbt[1].block_table.np[0, :3].tolist() == [20, 21, 22]
    assert mgbt[3].block_table.np[0, :3].tolist() == [40, 41, 42]
    assert mgbt[4].num_blocks_per_row[0] == 0
    parked = mgbt.park_rows([0])
    assert mgbt[2].num_blocks_per_row[0] == 0
    mgbt.restore_rows(
        [2],
        parked,
        [0],
        [([10, 11, 12], [20, 21, 22, 23], [30, 31, 32], [40, 41, 42], [], [])],
    )
    assert mgbt[1].block_table.np[2, :4].tolist() == [20, 21, 22, 23]
    assert mgbt[3].block_table.np[2, :3].tolist() == [40, 41, 42]
    mgbt.swap_row(0, 2)
    assert mgbt[1].block_table.np[0, :4].tolist() == [20, 21, 22, 23]
    mgbt.move_row(0, 1)
    assert mgbt[2].block_table.np[1, :3].tolist() == [30, 31, 32]
    mgbt.clear_row(1)
    assert mgbt[2].num_blocks_per_row[1] == 0


def test_flashmla_sparse_builder_stacked_view_shares_common_fields():
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseMetadata,
        FlashMLASparseMetadataBuilder,
    )
    from vllm.v1.attention.backends.utils import flush_step_work
    from vllm.v1.unified_kv.sparse_mla_split import SparseMLAUnifiedKVMetadata

    assert FlashMLASparseMetadataBuilder.supports_stacked_family_build is True
    b0 = object.__new__(FlashMLASparseMetadataBuilder)
    b1 = object.__new__(FlashMLASparseMetadataBuilder)
    for b in (b0, b1):
        b.unified_kv_split = True
        b.is_valid_token_buffer = torch.zeros(16, dtype=torch.bool, device="cuda")
    qsl = torch.tensor([0, 3, 6], dtype=torch.int32, device="cuda")
    bt0 = torch.ones((2, 8), dtype=torch.int32, device="cuda")
    bt1 = torch.full((2, 8), 2, dtype=torch.int32, device="cuda")
    sm0 = torch.tensor([0, 1, -1, 2, 3, 4], dtype=torch.int64, device="cuda")
    sm1 = torch.tensor([5, -1, 6, 7, 8, -1], dtype=torch.int64, device="cuda")
    req_id_per_token = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([64, 64], dtype=torch.int32, device="cuda")
    ukv0 = SparseMLAUnifiedKVMetadata(
        num_decodes=2,
        num_decode_tokens=6,
        token_to_req=req_id_per_token,
        is_valid=b0.is_valid_token_buffer[:6],
        seq_lens=seq_lens,
        request_ids=("r0", "r1"),
        request_generations=(0, 0),
        prompt_lens=(60, 60),
        seq_lens_cpu=(64, 64),
        token_request_ids=("r0",) * 3 + ("r1",) * 3,
        token_request_generations=(0,) * 6,
        worker_lru=None,
        group_idx=1,
        row_index_map={"r0": 0, "r1": 1},
        mirror_requests={},
        block_table_cpu=bt0.cpu(),
        block_table_gpu=bt0,
        block_table_row_lens=torch.tensor([4, 4]),
    )
    template = FlashMLASparseMetadata(
        num_reqs=2,
        max_query_len=3,
        num_actual_tokens=6,
        max_seq_len=64,
        query_start_loc=qsl,
        slot_mapping=sm0,
        block_table=bt0,
        req_id_per_token=req_id_per_token,
        block_size=16,
        topk_tokens=2048,
        fp8_extra_metadata=None,
        fp8_use_mixed_batch=True,
        unified_kv=ukv0,
    )
    cm1 = SimpleNamespace(
        slot_mapping=sm1,
        block_table_tensor=bt1,
        unified_kv_group_idx=2,
        unified_kv_block_table_cpu=bt1.cpu(),
        unified_kv_block_table_gpu=bt1,
        unified_kv_block_table_row_lens=torch.tensor([4, 4]),
    )
    step_objects: dict = {}
    view1 = b1.build_stacked_view(template, cm1, step_objects)
    flush_step_work(step_objects)
    assert view1.block_table is bt1
    assert view1.slot_mapping is sm1
    assert view1.unified_kv is not None
    assert view1.unified_kv.group_idx == 2
    assert view1.unified_kv.is_valid.tolist() == [True, False, True, True, True, False]
