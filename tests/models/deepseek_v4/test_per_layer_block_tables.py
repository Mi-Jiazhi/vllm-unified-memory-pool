# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from collections import OrderedDict
from copy import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

import vllm.models.deepseek_v4.sparse_mla as sparse_mla
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadataBuilder,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, defer_step_work
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu.attn_utils import build_block_tables_by_layer
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.ubatch_utils import UBatchSlice

pytestmark = pytest.mark.cpu_test

CSA_LAYER_2 = "model.layers.2.self_attn"
CSA_LAYER_4 = "model.layers.4.self_attn"
INDEXER_LAYER = "model.layers.2.self_attn.indexer.k_cache"


def make_spec(*, compress_ratio: int = 4) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=64 if compress_ratio == 4 else 256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=compress_ratio,
        model_version="deepseek_v4",
    )


def make_common_metadata(
    fallback_table: torch.Tensor,
    block_table_by_layer: dict[str, torch.Tensor],
) -> CommonAttentionMetadata:
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([1], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=1,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        block_table_tensor=fallback_table,
        slot_mapping=torch.tensor([0], dtype=torch.int64),
        block_table_by_layer=block_table_by_layer,
        positions=torch.tensor([0], dtype=torch.int64),
    )


def make_csa_builder(layer_name: str) -> DeepseekV4FlashMLAMetadataBuilder:
    builder = object.__new__(DeepseekV4FlashMLAMetadataBuilder)
    builder.layer_names = [layer_name]
    builder.kv_cache_spec = make_spec()
    builder.compress_ratio = 4
    builder.topk_tokens = 1
    builder.req_id_per_token_buffer = torch.empty(1, dtype=torch.int32)
    builder.compressed_slot_mapping_buffer = torch.empty(1, dtype=torch.int64)
    builder.device = torch.device("cpu")
    return builder


def test_worker_maps_each_layer_to_its_group_block_table():
    csa_2_table = torch.tensor([[2, 3]], dtype=torch.int32)
    csa_4_table = torch.tensor([[4, 5]], dtype=torch.int32)
    indexer_table = torch.tensor([[20]], dtype=torch.int32)
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([CSA_LAYER_2], make_spec()),
            KVCacheGroupSpec([CSA_LAYER_4], make_spec()),
            KVCacheGroupSpec(
                [INDEXER_LAYER],
                make_spec(compress_ratio=1),
            ),
        ],
    )

    block_table_by_layer = build_block_tables_by_layer(
        (csa_2_table, csa_4_table, indexer_table),
        config,
    )

    assert block_table_by_layer[CSA_LAYER_2] is csa_2_table
    assert block_table_by_layer[CSA_LAYER_4] is csa_4_table
    assert block_table_by_layer[INDEXER_LAYER] is indexer_table


def test_csa_metadata_builder_selects_current_layer_table(
    monkeypatch: pytest.MonkeyPatch,
):
    fallback_table = torch.tensor([[99]], dtype=torch.int32)
    csa_2_table = torch.tensor([[11]], dtype=torch.int32)
    csa_4_table = torch.tensor([[22]], dtype=torch.int32)
    common = make_common_metadata(
        fallback_table,
        {
            CSA_LAYER_2: csa_2_table,
            CSA_LAYER_4: csa_4_table,
            INDEXER_LAYER: torch.tensor([[33]], dtype=torch.int32),
        },
    )
    captured: dict[str, torch.Tensor] = {}

    def fake_compressed_slot_mapping(
        num_actual_tokens,
        query_start_loc,
        seq_lens,
        block_table,
        storage_block_size,
        compress_ratio,
        out,
    ):
        del (
            query_start_loc,
            seq_lens,
            storage_block_size,
            compress_ratio,
        )
        captured["block_table"] = block_table
        out[:num_actual_tokens].zero_()
        return out[:num_actual_tokens]

    monkeypatch.setattr(
        sparse_mla,
        "get_compressed_slot_mapping",
        fake_compressed_slot_mapping,
    )
    monkeypatch.setattr(
        sparse_mla,
        "np_to_pinned_tensor",
        torch.from_numpy,
    )

    metadata = make_csa_builder(CSA_LAYER_2).build(
        common_prefix_len=0,
        common_attn_metadata=common,
    )

    torch.testing.assert_close(captured["block_table"], csa_2_table)
    assert metadata.block_table is csa_2_table
    assert metadata.block_table is not fallback_table


def test_swapping_layer_tables_is_observable(
    monkeypatch: pytest.MonkeyPatch,
):
    expected_table = torch.tensor([[11]], dtype=torch.int32)
    wrong_table = torch.tensor([[22]], dtype=torch.int32)
    common = make_common_metadata(
        torch.tensor([[99]], dtype=torch.int32),
        {
            CSA_LAYER_2: wrong_table,
            CSA_LAYER_4: expected_table,
        },
    )
    monkeypatch.setattr(
        sparse_mla,
        "get_compressed_slot_mapping",
        lambda num_actual_tokens, *args, out, **kwargs: out[:num_actual_tokens],
    )
    monkeypatch.setattr(
        sparse_mla,
        "np_to_pinned_tensor",
        torch.from_numpy,
    )

    metadata = make_csa_builder(CSA_LAYER_2).build(
        common_prefix_len=0,
        common_attn_metadata=common,
    )

    with pytest.raises(AssertionError):
        torch.testing.assert_close(metadata.block_table, expected_table)


def test_missing_layer_table_fails_closed():
    common = make_common_metadata(
        torch.tensor([[99]], dtype=torch.int32),
        {CSA_LAYER_4: torch.tensor([[22]], dtype=torch.int32)},
    )

    with pytest.raises(KeyError, match=CSA_LAYER_2):
        common.for_layer(CSA_LAYER_2)


def test_duplicate_layer_group_mapping_is_rejected():
    table_0 = torch.tensor([[1]], dtype=torch.int32)
    table_1 = torch.tensor([[2]], dtype=torch.int32)
    config = MagicMock()
    config.kv_cache_groups = [
        MagicMock(layer_names=[CSA_LAYER_2]),
        MagicMock(layer_names=[CSA_LAYER_2]),
    ]

    with pytest.raises(ValueError, match="multiple groups"):
        build_block_tables_by_layer((table_0, table_1), config)


class _MetadataBuilder:
    supports_stacked_family_build = True
    supports_update_block_table = False
    steady_decode_refresh_writes_block_table = False

    def __init__(self):
        self.build_calls = []
        self.view_calls = []
        self.prefixes = []

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        self.build_calls.append(common_attn_metadata)
        self.prefixes.append(common_prefix_len)
        return common_attn_metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        return self.build(0, common_attn_metadata)

    def build_stacked_view(self, template, common_attn_metadata):
        self.view_calls.append(common_attn_metadata)
        return common_attn_metadata


class _MetadataBlockTables(list):
    @property
    def block_tables(self):
        return self


def _make_metadata_runner():
    cpu_tables = torch.arange(36, dtype=torch.int32).reshape(3, 3, 4)
    device_tables = cpu_tables.clone()
    tables = _MetadataBlockTables()
    for gid in range(3):
        gpu_table = device_tables[gid]
        tables.append(
            SimpleNamespace(
                blocks_per_kv_block=1,
                block_table=SimpleNamespace(cpu=cpu_tables[gid], gpu=gpu_table),
                num_blocks_per_row=np.array([2, 3, 0], dtype=np.int32),
                get_device_tensor=lambda n, table=gpu_table: table[:n],
                mark_dirty=Mock(),
            )
        )
    tables.stacked_families = [
        SimpleNamespace(
            group_indices=[0, 1],
            block_buffer=SimpleNamespace(gpu=device_tables[:2]),
        )
    ]
    builders = [_MetadataBuilder() for _ in tables]
    attn_groups = [
        [
            SimpleNamespace(
                layer_names=[f"layer{gid}"],
                get_metadata_builder=Mock(return_value=builder),
            )
        ]
        for gid, builder in enumerate(builders)
    ]
    prompt_lens = torch.tensor([8, 12, 0], dtype=torch.int32)
    computed = torch.tensor([9, 13, 0], dtype=torch.int32)
    input_batch = SimpleNamespace(
        block_table=tables,
        req_ids=["a", "b"],
        req_id_to_index={"a": 0, "b": 1},
        num_prompt_tokens_cpu_tensor=prompt_lens,
        num_prompt_tokens=prompt_lens.numpy(),
        num_computed_tokens_cpu_tensor=computed,
        num_computed_tokens_cpu=computed.numpy(),
    )
    runner = SimpleNamespace(
        input_batch=input_batch,
        attn_groups=attn_groups,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=make_spec()) for _ in tables]
        ),
        query_start_loc=SimpleNamespace(
            cpu=torch.tensor([0, 1, 2, 2], dtype=torch.int32),
            gpu=torch.tensor([0, 1, 2, 2], dtype=torch.int32),
        ),
        seq_lens=torch.tensor([10, 14, 0], dtype=torch.int32),
        optimistic_seq_lens_cpu=torch.tensor([10, 14, 0], dtype=torch.int32),
        positions=torch.tensor([9, 13, 0], dtype=torch.int64),
        requests={
            "a": SimpleNamespace(request_generation=7),
            "b": SimpleNamespace(request_generation=11),
        },
        speculative_config=None,
        has_drafter=False,
        routed_experts_initialized=False,
        use_async_spec_decode=False,
        is_mm_prefix_lm=False,
        model_config=SimpleNamespace(rswa_window=None),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        dcp_world_size=1,
        max_model_len=256,
        device=torch.device("cpu"),
        _get_unified_kv_worker_lru=lambda: None,
        _get_unified_kv_token_buffer=lambda: None,
        _get_encoder_seq_lens=lambda *args, **kwargs: (None, None),
        _steady_decode_attn_plans=OrderedDict(),
        _steady_decode_plan_capacity=1,
        _steady_decode_last_layout=None,
    )
    return runner, builders


def _build_metadata_step(runner, **kwargs):
    return GPUModelRunner._build_attention_metadata(
        runner,
        num_tokens=2,
        num_reqs=2,
        max_query_len=1,
        num_tokens_padded=3,
        num_reqs_padded=3,
        slot_mappings={gid: torch.zeros(3, dtype=torch.int64) for gid in range(3)},
        **kwargs,
    )[0]


def test_runner_static_tables_are_shared_live_and_group_local(monkeypatch):
    runner, builders = _make_metadata_runner()
    from_numpy = Mock(wraps=torch.from_numpy)
    monkeypatch.setattr(torch, "from_numpy", from_numpy)
    first = _build_metadata_step(runner)
    cache = runner._attention_metadata_static_cache
    assert from_numpy.call_count == 3
    # Only the representative builds; siblings still get their own table slices.
    assert [len(builder.build_calls) for builder in builders] == [1, 0, 1]
    for gid in range(3):
        metadata = first[f"layer{gid}"]
        table = runner.input_batch.block_table[gid]
        assert metadata.unified_kv_block_table_cpu is table.block_table.cpu
        assert metadata.unified_kv_block_table_gpu is table.block_table.gpu
        row_lens = metadata.unified_kv_block_table_row_lens
        assert row_lens is cache.block_tables[gid][2]
        assert row_lens.data_ptr() == table.num_blocks_per_row.ctypes.data
        table.num_blocks_per_row[0] = gid + 1
        assert row_lens[0].item() == gid + 1
        row_lens[1] = 1
        assert table.num_blocks_per_row[1] == 1
    first["layer1"].unified_kv_block_table_cpu[0, 0] = 999
    assert first["layer0"].unified_kv_block_table_cpu[0, 0].item() != 999
    second = _build_metadata_step(runner)
    assert runner._attention_metadata_static_cache is cache
    assert from_numpy.call_count == 3
    # One initial eligibility lookup, plus the representative's two builds.
    assert runner.attn_groups[0][0].get_metadata_builder.call_count == 3
    assert runner.attn_groups[1][0].get_metadata_builder.call_count == 1
    for gid in range(3):
        assert second[f"layer{gid}"] is not first[f"layer{gid}"]
        assert (
            second[f"layer{gid}"].unified_kv_block_table_row_lens
            is first[f"layer{gid}"].unified_kv_block_table_row_lens
        )


def test_runner_same_shape_steps_refresh_identities_and_request_values():
    runner, _ = _make_metadata_runner()
    first = _build_metadata_step(runner)
    old_query = first["layer0"].query_start_loc_cpu
    old_family = first["layer0"].unified_kv_stacked_block_table
    runner.input_batch.req_ids[:] = ["c", "b"]
    runner.input_batch.req_id_to_index.clear()
    runner.input_batch.req_id_to_index.update({"c": 0, "b": 1})
    runner.requests.pop("a")
    runner.requests["c"] = SimpleNamespace(request_generation=19)
    runner.input_batch.num_prompt_tokens[0] = 20
    runner.input_batch.num_computed_tokens_cpu[:] = [20, 14, 0]
    runner.seq_lens[:] = torch.tensor([21, 15, 0])
    runner.optimistic_seq_lens_cpu.copy_(runner.seq_lens)
    second = _build_metadata_step(runner)
    for gid in range(3):
        metadata = second[f"layer{gid}"]
        assert metadata is not first[f"layer{gid}"]
        assert metadata.query_start_loc_cpu is not old_query
        assert metadata.query_start_loc_cpu.data_ptr() == old_query.data_ptr()
        assert metadata.unified_kv_request_ids == ("c", "b", None)
        assert metadata.unified_kv_request_generations == (19, 11, 0)
        assert metadata.unified_kv_prompt_lens == (20, 12, 0)
        assert metadata.unified_kv_computed_starts == (20, 14)
        assert metadata.seq_lens.tolist() == [21, 15, 0]
        assert metadata.max_seq_len == 21
    new_family = second["layer0"].unified_kv_stacked_block_table
    assert new_family is not old_family
    assert new_family.data_ptr() == old_family.data_ptr()
    assert second["layer1"].unified_kv_stacked_block_table is new_family
    assert first["layer0"].unified_kv_request_ids == ("a", "b", None)


@pytest.mark.parametrize("owner", ["input_batch", "kv_cache_config", "attn_groups"])
def test_runner_static_cache_rebuilds_on_owner_replacement(owner):
    runner, _ = _make_metadata_runner()
    first = _build_metadata_step(runner)
    cache = runner._attention_metadata_static_cache
    replacement, _ = _make_metadata_runner()
    setattr(runner, owner, getattr(replacement, owner))
    second = _build_metadata_step(runner)
    current = runner._attention_metadata_static_cache
    assert current is not cache
    assert getattr(current, owner) is getattr(runner, owner)
    for gid in range(3):
        assert (
            second[f"layer{gid}"].unified_kv_block_table_cpu
            is runner.input_batch.block_table[gid].block_table.cpu
        )
    if owner == "input_batch":
        assert (
            second["layer1"].unified_kv_block_table_cpu
            is not first["layer1"].unified_kv_block_table_cpu
        )
    if owner == "attn_groups":
        assert current.stacked_family_candidates[0].builder is (
            runner.attn_groups[0][0].get_metadata_builder.return_value
        )


def test_runner_wake_rebuilds_replaced_buffers_without_owner_replacement():
    runner, _ = _make_metadata_runner()
    _build_metadata_step(runner)
    cache = runner._attention_metadata_static_cache
    replacement, _ = _make_metadata_runner()
    runner.input_batch.block_table = replacement.input_batch.block_table
    refresh_slot_mapping = Mock()
    runner.input_batch.block_table.refresh_slot_mapping_metadata = refresh_slot_mapping
    runner.init_fp8_kv_scales = Mock()
    GPUModelRunner.post_kv_cache_wake_up(runner)
    assert runner._attention_metadata_static_cache is None
    runner.init_fp8_kv_scales.assert_called_once_with()
    refresh_slot_mapping.assert_called_once_with()
    metadata = _build_metadata_step(runner)
    assert runner._attention_metadata_static_cache is not cache
    assert metadata["layer1"].unified_kv_block_table_gpu is (
        replacement.input_batch.block_table[1].block_table.gpu
    )


def test_runner_initialize_rebuilds_cache_after_replacing_input_buffers(monkeypatch):
    fake, _ = _make_metadata_runner()
    runner = object.__new__(GPUModelRunner)
    runner.__dict__.update(fake.__dict__)
    _build_metadata_step(runner)
    previous = runner._attention_metadata_static_cache
    replacement, _ = _make_metadata_runner()

    def replace_input_buffers(*args):
        assert runner._attention_metadata_static_cache is None
        runner.input_batch.block_table = replacement.input_batch.block_table
        runner.attn_groups[:] = replacement.attn_groups

    runner.vllm_config = SimpleNamespace(mamba_config=None)
    runner.may_add_encoder_only_layers_to_kv_cache_config = Mock()
    runner.maybe_add_kv_sharing_layers_to_kv_cache_groups = Mock()
    runner.initialize_attn_backend = Mock()
    runner.initialize_metadata_builders = Mock()
    runner.may_reinitialize_input_batch = Mock(side_effect=replace_input_buffers)
    runner._configure_incremental_block_table_commit = Mock()
    runner.initialize_kv_cache_tensors = Mock(return_value={})
    runner._initialize_swa_decode_groups = Mock()
    module = "vllm.v1.worker.gpu_model_runner"
    monkeypatch.setattr(f"{module}.initialize_mamba_ssu_backend", Mock())
    monkeypatch.setattr(
        f"{module}.prepare_kernel_block_sizes", Mock(return_value=[64] * 3)
    )
    monkeypatch.setattr(f"{module}.has_kv_transfer_group", lambda: False)
    runner.initialize_kv_cache(runner.kv_cache_config)
    current = runner._attention_metadata_static_cache
    assert current is not None and current is not previous
    assert current.input_batch is previous.input_batch
    assert current.attn_groups is previous.attn_groups
    assert current.block_tables[1][1] is (
        replacement.input_batch.block_table[1].block_table.gpu
    )
    assert current.stacked_family_candidates[0].builder is (
        replacement.attn_groups[0][0].get_metadata_builder.return_value
    )


@pytest.mark.parametrize("condition", ["cascade", "speculative", "microbatch"])
def test_runner_static_family_eligibility_keeps_step_conditions_dynamic(condition):
    runner, builders = _make_metadata_runner()
    _build_metadata_step(runner)
    cache = runner._attention_metadata_static_cache
    kwargs = {}
    if condition == "cascade":
        kwargs["cascade_attn_prefix_lens"] = [[0], [4], [0]]
    elif condition == "speculative":
        runner.speculative_config = SimpleNamespace()
        runner.drafter = SimpleNamespace()
    else:
        kwargs["ubatch_slices"] = [
            UBatchSlice(slice(0, 1), slice(0, 1)),
            UBatchSlice(slice(1, 2), slice(1, 2)),
        ]
    _build_metadata_step(runner, **kwargs)
    assert runner._attention_metadata_static_cache is cache
    assert len(builders[1].build_calls) == (2 if condition == "microbatch" else 1)
    if condition == "cascade":
        assert builders[1].prefixes == [4]
    runner.speculative_config = None
    _build_metadata_step(runner)
    assert len(builders[0].view_calls) == 2


@pytest.mark.parametrize("invalid_layout", ["hybrid", "cpu", "gpu", "row_lens"])
def test_runner_static_cache_revalidates_layout_on_rebuild(invalid_layout):
    runner, _ = _make_metadata_runner()
    _build_metadata_step(runner)
    runner.input_batch = copy(runner.input_batch)
    table = runner.input_batch.block_table[1]
    if invalid_layout == "hybrid":
        table.blocks_per_kv_block = 2
        error = "non-hybrid"
    else:
        error = "contiguous"
        if invalid_layout == "row_lens":
            table.num_blocks_per_row = np.zeros(6, dtype=np.int32)[::2]
        else:
            tensor = getattr(table.block_table, invalid_layout)
            setattr(table.block_table, invalid_layout, tensor.T)
    with pytest.raises(RuntimeError, match=error):
        _build_metadata_step(runner)


def test_runner_profiling_cleanup_releases_cached_builders(monkeypatch):
    runner, builders = _make_metadata_runner()
    _build_metadata_step(runner)
    references = [weakref.ref(builder) for builder in builders]
    del builders
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    group = _MetadataBuilder()
    group_reference = weakref.ref(group)
    runner._swa_decode_groups = [group]
    del group
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(torch.accelerator, "empty_cache", Mock())
    monkeypatch.setattr(
        "vllm.v1.unified_kv.staging_registry.clear_staging_providers", Mock()
    )

    GPUModelRunner._cleanup_profiling_kv_cache(runner)

    assert runner._attention_metadata_static_cache is None
    assert runner._swa_decode_groups == []
    assert all(reference() is None for reference in references)
    assert group_reference() is None


class _RefreshingBuilder(_MetadataBuilder):
    """Builds copies: the runner reuses a group's common metadata across steps."""

    def __init__(self):
        super().__init__()
        self.supported = True
        self.declines = False
        self.refresh_calls = []

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        return copy(super().build(common_prefix_len, common_attn_metadata))

    def build_stacked_view(self, template, common_attn_metadata):
        return copy(super().build_stacked_view(template, common_attn_metadata))

    def supports_steady_decode_refresh(self, metadata):
        return self.supported

    def refresh_steady_decode(self, metadata, common_attn_metadata, step_objects):
        self.refresh_calls.append((metadata, common_attn_metadata))
        if self.declines:
            return None
        return copy(common_attn_metadata)


def _make_steady_runner():
    fake, _ = _make_metadata_runner()
    builders = [_RefreshingBuilder() for _ in fake.attn_groups]
    for groups, builder in zip(fake.attn_groups, builders):
        groups[0].get_metadata_builder = Mock(return_value=builder)
    runner = object.__new__(GPUModelRunner)
    runner.__dict__.update(fake.__dict__)
    return runner, builders


def _plan(runner):
    plans = list(runner._steady_decode_attn_plans.values())
    assert len(plans) <= 1
    return plans[0] if plans else None


def _steady_step(runner, **overrides):
    kwargs = dict(
        num_tokens=2,
        num_reqs=2,
        max_query_len=1,
        num_tokens_padded=3,
        num_reqs_padded=3,
        slot_mappings={gid: torch.zeros(3, dtype=torch.int64) for gid in range(3)},
        steady_decode_reuse=True,
    )
    kwargs.update(overrides)
    return GPUModelRunner._build_attention_metadata(runner, **kwargs)[0]


def _advance_decode(runner):
    runner.input_batch.num_computed_tokens_cpu[:2] += 1
    runner.seq_lens[:2] += 1
    runner.optimistic_seq_lens_cpu[:2] += 1


def _build_counts(builders):
    return [len(b.build_calls) + len(b.view_calls) for b in builders]


def test_steady_decode_refreshes_an_unchanged_layout_without_rebuilding():
    runner, builders = _make_steady_runner()
    first = _steady_step(runner)
    assert _plan(runner) is not None
    counts = _build_counts(builders)
    _advance_decode(runner)
    second = _steady_step(runner)
    assert _build_counts(builders) == counts
    # Family representative and its sibling view, then the standalone group.
    assert [len(b.refresh_calls) for b in builders] == [2, 0, 1]
    assert list(second) == list(first)
    query = second["layer0"].query_start_loc_cpu
    assert query is not first["layer0"].query_start_loc_cpu
    assert query.data_ptr() == first["layer0"].query_start_loc_cpu.data_ptr()
    for gid in range(3):
        metadata = second[f"layer{gid}"]
        assert metadata is not first[f"layer{gid}"]
        assert metadata.query_start_loc_cpu is query
        assert metadata.max_seq_len == 15
        assert metadata.unified_kv_computed_starts == (10, 14)
        assert metadata.block_table_tensor is first[f"layer{gid}"].block_table_tensor

    _advance_decode(runner)
    third = _steady_step(runner)
    previous = [
        metadata
        for metadata, _ in builders[0].refresh_calls[2:] + builders[2].refresh_calls[1:]
    ]
    expected = [second["layer0"], second["layer1"], second["layer2"]]
    assert all(a is b for a, b in zip(previous, expected, strict=True))
    assert third["layer2"].max_seq_len == 16


@pytest.mark.parametrize(
    "change", ["request", "generation", "padding", "prefill", "no_reuse"]
)
def test_steady_decode_rebuilds_when_the_layout_changes(change):
    runner, builders = _make_steady_runner()
    _steady_step(runner)
    kwargs = {}
    if change == "request":
        runner.input_batch.req_ids[:] = ["c", "b"]
        runner.requests["c"] = SimpleNamespace(request_generation=1)
    elif change == "generation":
        runner.requests["a"].request_generation += 1
    elif change == "padding":
        kwargs = dict(num_tokens_padded=None, num_reqs_padded=None)
    elif change == "prefill":
        kwargs = dict(max_query_len=2)
    else:
        # e.g. a dummy run: it may not reuse and must drop the plan.
        _steady_step(runner, steady_decode_reuse=False)
        assert _plan(runner) is None
    counts = _build_counts(builders)
    _steady_step(runner, **kwargs)
    assert _build_counts(builders) == [counts[0] + 2, 0, counts[2] + 1]
    assert all(not b.refresh_calls for b in builders)
    assert (_plan(runner) is None) == (change == "prefill")


def test_steady_decode_falls_back_to_a_full_build_when_a_refresh_declines():
    runner, builders = _make_steady_runner()
    _steady_step(runner)
    counts = _build_counts(builders)
    builders[2].declines = True
    _advance_decode(runner)
    metadata = _steady_step(runner)
    assert _build_counts(builders) == [counts[0] + 2, 0, counts[2] + 1]
    assert metadata["layer2"].max_seq_len == 15
    assert _plan(runner) is not None


class _MultiLayoutBuilder(_RefreshingBuilder):
    steady_decode_refresh_multi_layout = True


@pytest.mark.parametrize("multi_layout", [False, True])
def test_steady_decode_keeps_a_plan_per_cadence_layout(multi_layout):
    runner, builders = _make_steady_runner()
    if multi_layout:
        builders = [_MultiLayoutBuilder() for _ in builders]
        for groups, builder in zip(runner.attn_groups, builders):
            groups[0].get_metadata_builder = Mock(return_value=builder)
    runner._steady_decode_plan_capacity = 2
    token_buffer = Mock()
    runner._get_unified_kv_token_buffer = lambda: token_buffer
    for req_id, generation in (("c", 3), ("d", 5), ("e", 2), ("f", 4)):
        runner.requests[req_id] = SimpleNamespace(request_generation=generation)

    def use(*req_ids):
        runner.input_batch.req_ids[:] = req_ids
        runner.input_batch.req_id_to_index.clear()
        runner.input_batch.req_id_to_index.update(
            {req_id: i for i, req_id in enumerate(req_ids)}
        )

    # Two cadence phases take turns.
    _steady_step(runner)
    use("c", "d")
    _steady_step(runner)
    assert len(runner._steady_decode_attn_plans) == 2
    counts = _build_counts(builders)
    use("a", "b")
    metadata = _steady_step(runner)
    assert (_build_counts(builders) == counts) == multi_layout
    assert metadata["layer0"].unified_kv_request_ids == ("a", "b", None)
    token_buffer.sync_rows.assert_called_with(["a", "b"])
    # A third layout evicts the least recently used one.
    use("e", "f")
    _steady_step(runner)
    assert [layout[3] for layout in runner._steady_decode_attn_plans] == [
        ("a", "b"),
        ("e", "f"),
    ]


def test_steady_decode_needs_every_builder_to_support_refresh():
    runner, builders = _make_steady_runner()
    builders[2].supported = False
    _steady_step(runner)
    assert _plan(runner) is None
    _steady_step(runner)
    assert all(not b.refresh_calls for b in builders)


def test_steady_decode_flushes_deferred_work_after_the_last_group():
    runner, builders = _make_steady_runner()
    flushed = []

    def flush(items):
        flushed.append((list(items), sum(len(b.refresh_calls) for b in builders)))

    for builder in builders:
        original = builder.refresh_steady_decode

        def refresh(metadata, common, step_objects, original=original):
            defer_step_work(step_objects, flush, common.unified_kv_group_idx)
            return original(metadata, common, step_objects)

        builder.refresh_steady_decode = refresh
    _steady_step(runner)
    assert not flushed
    _steady_step(runner)
    assert flushed == [([0, 1, 2], 3)]


class _TableWritingBuilder(_RefreshingBuilder):
    steady_decode_refresh_writes_block_table = True


@pytest.mark.parametrize("writer", [False, True])
def test_steady_decode_needs_in_place_writers_to_own_their_tables(writer):
    runner, builders = _make_steady_runner()
    tables = runner.input_batch.block_table
    tables[2].block_table = tables[0].block_table
    if writer:
        builders[2] = _TableWritingBuilder()
        runner.attn_groups[2][0].get_metadata_builder = Mock(return_value=builders[2])
    _steady_step(runner)
    assert (_plan(runner) is None) == writer


def test_steady_decode_renulls_padding_rows_each_step():
    runner, builders = _make_steady_runner()
    tables = runner.input_batch.block_table
    _steady_step(runner)
    full_build_marks = [list(table.mark_dirty.call_args_list) for table in tables]
    for table in tables:
        table.mark_dirty.reset_mock()
        # The next commit restores the padding rows from the host table.
        table.block_table.gpu[2:] = 5
    _steady_step(runner)
    assert builders[2].refresh_calls
    for table, marks in zip(tables, full_build_marks):
        assert table.block_table.gpu[2:].eq(NULL_BLOCK_ID).all()
        assert table.mark_dirty.call_args_list == marks


def _draft_runner():
    """Two requests, each one new token plus two drafts; group 2 drafts."""
    from vllm.v1.spec_decode.eagle import EagleProposer

    runner, builders = _make_steady_runner()
    runner.has_drafter = True
    runner.drafter = object.__new__(EagleProposer)
    runner.drafter.kv_cache_gid = 2
    runner.query_start_loc = SimpleNamespace(
        cpu=torch.tensor([0, 3, 6, 6], dtype=torch.int32),
        gpu=torch.tensor([0, 3, 6, 6], dtype=torch.int32),
    )
    return runner, builders


def _draft_step(runner, padded, **overrides):
    kwargs = dict(
        num_tokens=6,
        num_reqs=2,
        max_query_len=3,
        num_tokens_padded=9 if padded else 6,
        num_reqs_padded=3 if padded else 2,
        slot_mappings={gid: torch.zeros(9, dtype=torch.int64) for gid in range(3)},
        use_spec_decode=True,
        steady_decode_reuse=True,
    )
    kwargs.update(overrides)
    return GPUModelRunner._build_attention_metadata(runner, **kwargs)


@pytest.mark.parametrize("padded", [True, False])
def test_steady_decode_refreshes_draft_steps_and_copies_the_drafter_metadata(
    padded,
):
    runner, builders = _draft_runner()
    _, drafter_cm = _draft_step(runner, padded)
    plan = _plan(runner)
    assert plan is not None and plan.drafter_cm is not None
    assert drafter_cm is not plan.drafter_cm
    assert (drafter_cm.num_reqs, drafter_cm.num_actual_tokens) == (2, 6)
    # The drafter reassigns fields of the metadata it is handed.
    drafter_cm.num_actual_tokens = 2
    drafter_cm.max_query_len = 1
    drafter_cm.query_start_loc = torch.arange(3)
    counts = _build_counts(builders)
    _advance_decode(runner)
    metadata, refreshed_cm = _draft_step(runner, padded)
    assert _build_counts(builders) == counts
    assert refreshed_cm is not drafter_cm and refreshed_cm is not plan.drafter_cm
    assert (refreshed_cm.num_reqs, refreshed_cm.num_actual_tokens) == (2, 6)
    assert refreshed_cm.max_query_len == 3
    assert refreshed_cm.max_seq_len == 15
    assert refreshed_cm.query_start_loc_cpu.tolist()[:3] == [0, 3, 6]
    assert refreshed_cm.query_start_loc is not drafter_cm.query_start_loc
    # The drafter's group was refreshed from its own, untouched metadata.
    assert metadata["layer2"].num_actual_tokens == (9 if padded else 6)
    assert metadata["layer2"].unified_kv_computed_starts == (10, 14)


@pytest.mark.parametrize("change", ["uneven", "drafter", "query_len"])
def test_steady_decode_needs_uniform_drafts_from_an_eagle_drafter(change):
    runner, builders = _draft_runner()
    kwargs = {}
    if change == "uneven":
        runner.query_start_loc.cpu[:] = torch.tensor([0, 3, 5, 5])
        kwargs = dict(num_tokens=5)
    elif change == "drafter":
        runner.drafter = SimpleNamespace(kv_cache_gid=2)
    _draft_step(runner, True, **kwargs)
    assert (_plan(runner) is None) == (change != "query_len")
    if change == "query_len":
        # The same requests without drafts are another layout.
        counts = _build_counts(builders)
        runner.query_start_loc.cpu[:] = torch.tensor([0, 1, 2, 2])
        _steady_step(runner, use_spec_decode=False)
        assert _build_counts(builders) == [counts[0] + 2, 0, counts[2] + 1]
        assert all(not b.refresh_calls for b in builders)
