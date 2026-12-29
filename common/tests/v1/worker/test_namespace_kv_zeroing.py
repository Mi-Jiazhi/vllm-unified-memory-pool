# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.block_pool_types import QualifiedBlockId
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.worker.cpu_model_runner import CPUModelRunner

pytestmark = pytest.mark.cpu_test


def make_runner_for_zeroing() -> tuple[CPUModelRunner, torch.Tensor, torch.Tensor]:
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    layer_0 = "model.layers.0.self_attn"
    layer_1 = "model.layers.1.self_attn"
    kv_0 = torch.ones((4, 2), dtype=torch.float32)
    kv_1 = torch.ones((4, 2), dtype=torch.float32)

    runner = CPUModelRunner.__new__(CPUModelRunner)
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([layer_0], spec),
            KVCacheGroupSpec([layer_1], spec),
        ],
    )
    runner.compilation_config = SimpleNamespace(
        static_forward_context={
            layer_0: SimpleNamespace(kv_cache=kv_0),
            layer_1: SimpleNamespace(kv_cache=kv_1),
        }
    )
    return runner, kv_0, kv_1


def test_qualified_zeroing_only_touches_owning_namespace():
    runner, kv_0, kv_1 = make_runner_for_zeroing()

    runner._zero_block_ids([QualifiedBlockId(0, 1)])

    assert torch.count_nonzero(kv_0[1]) == 0
    assert torch.all(kv_1[1] == 1)


def test_legacy_unqualified_zeroing_touches_all_groups():
    runner, kv_0, kv_1 = make_runner_for_zeroing()

    runner._zero_block_ids([1])

    assert torch.count_nonzero(kv_0[1]) == 0
    assert torch.count_nonzero(kv_1[1]) == 0
