# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses

import pytest
import torch

from vllm.v1.attention.backends.utils import replace_metadata


@dataclasses.dataclass
class _Plain:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    group_idx: int = 0
    shared: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class _Frozen:
    block_table: torch.Tensor
    group_idx: int = 0


@dataclasses.dataclass
class _PostInit:
    block_table: torch.Tensor
    num_rows: int = -1

    def __post_init__(self):
        self.num_rows = self.block_table.shape[0]


@dataclasses.dataclass
class _NoInitField:
    block_table: torch.Tensor
    derived: int = dataclasses.field(init=False, default=7)


def _state(obj):
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def test_plain_dataclass_matches_replace():
    template = _Plain(torch.zeros(2, 3), torch.zeros(4), group_idx=1)
    table = torch.ones(2, 3)
    view = replace_metadata(template, block_table=table, group_idx=5)
    expected = dataclasses.replace(template, block_table=table, group_idx=5)
    assert type(view) is _Plain
    assert view is not template
    assert _state(view).keys() == _state(expected).keys()
    for name, value in _state(expected).items():
        assert getattr(view, name) is value
    assert template.block_table is not table and template.group_idx == 1


def test_unknown_field_is_rejected_like_replace():
    template = _Plain(torch.zeros(1), torch.zeros(1))
    with pytest.raises(TypeError):
        replace_metadata(template, not_a_field=1)


def test_extra_instance_attribute_is_dropped_like_replace():
    template = _Plain(torch.zeros(1), torch.zeros(1))
    template.cache = object()
    view = replace_metadata(template, group_idx=2)
    assert not hasattr(view, "cache") and view.group_idx == 2


@pytest.mark.parametrize(
    "template, change, check",
    [
        (_Frozen(torch.zeros(1)), {"group_idx": 3}, lambda v: v.group_idx == 3),
        (
            _PostInit(torch.zeros(2, 1)),
            {"block_table": torch.zeros(5, 1)},
            lambda v: v.num_rows == 5,
        ),
    ],
)
def test_non_plain_dataclass_falls_back_to_replace(template, change, check):
    view = replace_metadata(template, **change)
    assert view is not template and check(view)


def test_init_false_field_is_reinitialized_like_replace():
    template = _NoInitField(torch.zeros(1))
    template.derived = 9
    view = replace_metadata(template, block_table=torch.ones(1))
    assert view.derived == dataclasses.replace(template).derived == 7
