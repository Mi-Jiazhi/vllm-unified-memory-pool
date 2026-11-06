# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v4.compressor import (
    CompressorMetadataBuilder,
    _clamp_block_tables,
)
from vllm.v1.attention.backends.utils import flush_step_work

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="pinned host memory needs CUDA"
)


class _SiblingBuilder(CompressorMetadataBuilder):
    """A second compressor spec's builder class in the same step."""


@pytest.fixture(autouse=True)
def _reset_step_cache(monkeypatch):
    monkeypatch.setattr(CompressorMetadataBuilder, "_host_token_to_req", None)


def test_builders_of_one_step_share_the_host_map():
    query_start_loc_cpu = torch.tensor([0, 1, 3, 3, 6], dtype=torch.int32)
    first = CompressorMetadataBuilder._token_to_req_host(query_start_loc_cpu, 4)
    second = _SiblingBuilder._token_to_req_host(query_start_loc_cpu, 4)
    assert second is first
    assert first.is_pinned()
    assert first.tolist() == [0, 1, 1, 3, 3, 3]


def test_new_step_recomputes_the_host_map():
    step_one = torch.tensor([0, 1, 2], dtype=torch.int32)
    first = CompressorMetadataBuilder._token_to_req_host(step_one, 2)
    # The runner slices a fresh query_start_loc_cpu view every step, after
    # rewriting the backing buffer in place.
    step_two = step_one.clone()
    step_two[2] = 4
    second = CompressorMetadataBuilder._token_to_req_host(step_two, 2)
    assert second is not first
    assert second.tolist() == [0, 1, 1, 1]
    assert first.tolist() == [0, 1]
    # A later step with the same map keeps its object.
    third = CompressorMetadataBuilder._token_to_req_host(step_two.clone(), 2)
    assert third is second


def test_steady_decode_refresh_restores_a_map_another_layout_overwrote():
    builder = _make_builder()
    table = torch.zeros((4, 2), dtype=torch.int32)

    def common(starts, num_reqs):
        return SimpleNamespace(
            block_table_by_layer=None,
            query_start_loc_cpu=torch.tensor(starts, dtype=torch.int32),
            num_reqs=num_reqs,
            block_table_tensor=table[:num_reqs],
            slot_mapping=torch.zeros(num_reqs, dtype=torch.int64),
        )

    # Three decodes padded to four, then another layout's build in between.
    first = builder.build(0, common([0, 1, 2, 3, 3], 4))
    builder.build(0, common([0, 2, 3], 2))
    assert builder.token_to_req_indices[:3].tolist() == [0, 0, 1]
    refreshed = builder.refresh_steady_decode(first, common([0, 1, 2, 3, 3], 4), {})
    assert refreshed is not None
    assert refreshed.token_to_req_indices.tolist() == [0, 1, 2]


def _make_builder(cls=CompressorMetadataBuilder):
    builder = object.__new__(cls)
    builder.block_size = 4
    builder.layer_names = ["compressor"]
    builder.token_to_req_indices = torch.zeros(8, dtype=torch.int32)
    return builder


def test_steady_decode_refresh_reclamps_and_keeps_the_request_map():
    builder = _make_builder()
    table = torch.tensor([[3, -1], [-1, 7]], dtype=torch.int32)
    common = SimpleNamespace(
        block_table_by_layer=None,
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_reqs=2,
        block_table_tensor=table,
        slot_mapping=torch.tensor([5, 9]),
    )
    first = builder.build(0, common)
    assert builder.supports_steady_decode_refresh(first)
    assert builder.steady_decode_refresh_writes_block_table
    # A later commit restores a remote sentinel from the host table.
    table[0, 1] = -1
    step_objects = {}
    second = builder.refresh_steady_decode(first, common, step_objects)
    assert second is not first
    assert second.block_table is table
    # The clamp waits for the batched flush after the last group.
    assert table[0, 1].item() == -1
    flush_step_work(step_objects)
    assert table.tolist() == [[3, 0], [0, 7]]
    assert second.slot_mapping is first.slot_mapping
    assert second.token_to_req_indices is first.token_to_req_indices
    assert second.token_to_req_indices.tolist() == [0, 1]


@pytest.mark.parametrize("rows", [1, 3, 16])
def test_grouped_clamp_matches_per_table_clamp(rows):
    full = [
        torch.randint(-3, 50, (32, 64 if i < 3 else 40), dtype=torch.int32).cuda()
        for i in range(5)
    ]
    expected = [table.clone() for table in full]
    for table in expected:
        table[:rows].clamp_(min=0)
    views = [table[:rows] for table in full]
    # Groups sharing a table pass the same view more than once.
    _clamp_block_tables(views + views[:2])
    for table, reference in zip(full, expected):
        assert torch.equal(table, reference)


class _OverridingBuilder(CompressorMetadataBuilder):
    def build(self, *args, **kwargs):
        return super().build(*args, **kwargs)


def test_steady_decode_refresh_is_off_for_builders_overriding_build():
    assert not _make_builder(_OverridingBuilder).supports_steady_decode_refresh(None)
