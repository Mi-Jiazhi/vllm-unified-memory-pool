# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.p2p.unified_kv_adapter import (
    P2PStaticWarmTransferAdapter,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff
from vllm.v1.unified_kv.static_transfer import (
    PackedStaticWarmTransfer,
    ProducerKVLifecycle,
    build_static_warm_group_transfer_plan,
    build_static_warm_transfer_spec,
    execute_static_warm_transfers,
    install_packed_static_warm_transfer,
    pack_static_warm_transfer,
)

pytestmark = pytest.mark.cpu_test


def make_handoff() -> UnifiedKVRequestHandoff:
    return UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={
            "layer.2": [1, 3],
            "layer.3": [0, 1, 2],
        },
        logical_page_count_by_layer={
            "layer.2": 4,
            "layer.3": 3,
        },
        storage_page_size_by_layer={
            "layer.2": 16,
            "layer.3": 64,
        },
        remote_owner_by_layer={
            "layer.2": "producer",
            "layer.3": None,
        },
        transfer_mode_by_layer={
            "layer.2": "partial",
            "layer.3": "full",
        },
    )


def make_kv_cache_config() -> KVCacheConfig:
    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    return KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["layer.2"], spec),
            KVCacheGroupSpec(["layer.3"], spec),
        ],
    )


def test_group_plan_preserves_layer_and_page_order():
    plan = build_static_warm_group_transfer_plan(
        handoff=make_handoff(),
        kv_cache_config=make_kv_cache_config(),
        local_block_ids=([7, 9], [20, 21, 22]),
        remote_block_ids=([100, 101, 102, 103], [200, 201, 202]),
    )

    assert plan.local_block_ids == ([7, 9], [20, 21, 22])
    assert plan.remote_block_ids == ([101, 103], [200, 201, 202])
    assert len(plan.transfers) == 2
    partial, full = plan.transfers
    assert partial.layer_name == "layer.2"
    assert partial.logical_page_ids == (1, 3)
    assert partial.source_block_ids == (101, 103)
    assert partial.target_block_ids == (7, 9)
    assert full.transfer_mode == "full"
    assert full.logical_page_ids == (0, 1, 2)


def test_group_plan_transfers_only_selected_window_pages():
    handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={"layer.3": [2, 3]},
        logical_page_count_by_layer={"layer.3": 4},
        storage_page_size_by_layer={"layer.3": 64},
        remote_owner_by_layer={"layer.3": None},
        transfer_mode_by_layer={"layer.3": "window"},
    )
    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer.3"], spec)],
    )

    plan = build_static_warm_group_transfer_plan(
        handoff=handoff,
        kv_cache_config=config,
        local_block_ids=([20, 21],),
        remote_block_ids=([100, 101, 102, 103],),
    )

    assert plan.remote_block_ids == ([102, 103],)
    assert plan.transfers[0].transfer_mode == "window"
    assert plan.transfers[0].logical_page_ids == (2, 3)


def test_pack_and_install_preserves_fp8_data_and_scales():
    spec = build_static_warm_transfer_spec(
        handoff=make_handoff(),
        layer_name="layer.2",
        namespace_id=0,
        source_blocks_by_logical_page={0: 0, 1: 2, 2: 1, 3: 3},
        target_blocks_by_logical_page={1: 4, 3: 1},
    )
    data = torch.arange(4 * 16, dtype=torch.uint8).reshape(4, 16)
    scales = torch.arange(4 * 2, dtype=torch.float32).reshape(4, 2)

    packed = pack_static_warm_transfer(
        spec,
        {"data": data, "scales": scales},
    )

    expected_bytes = 2 * 16 * data.element_size() + 2 * 2 * scales.element_size()
    assert packed.payload_bytes == expected_bytes
    assert torch.equal(packed.components["data"], data[[2, 3]])
    assert torch.equal(packed.components["scales"], scales[[2, 3]])

    target_data = torch.zeros(6, 16, dtype=torch.uint8)
    target_scales = torch.zeros(6, 2, dtype=torch.float32)
    install_packed_static_warm_transfer(
        packed,
        {"data": target_data, "scales": target_scales},
    )
    assert torch.equal(target_data[[4, 1]], data[[2, 3]])
    assert torch.equal(target_scales[[4, 1]], scales[[2, 3]])


def test_fake_and_legacy_backends_submit_one_operation_per_layer():
    handoff = make_handoff()
    specs = [
        build_static_warm_transfer_spec(
            handoff=handoff,
            layer_name=layer_name,
            namespace_id=namespace_id,
            source_blocks_by_logical_page=source,
            target_blocks_by_logical_page=target,
        )
        for layer_name, namespace_id, source, target in [
            ("layer.2", 0, {0: 0, 1: 1, 2: 2, 3: 3}, {1: 4, 3: 5}),
            ("layer.3", 1, {0: 6, 1: 7, 2: 8}, {0: 9, 1: 10, 2: 11}),
        ]
    ]
    tensor = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4)
    transfers = [pack_static_warm_transfer(spec, {"kv": tensor}) for spec in specs]
    submitted: list[PackedStaticWarmTransfer] = []
    adapter = P2PStaticWarmTransferAdapter(submitted.append)

    execute_static_warm_transfers(adapter, transfers)

    assert adapter.launch_count == len(specs)
    assert len(submitted) == len(specs)
    assert sum(len(item.spec.logical_page_ids) for item in submitted) == 5


def test_page16_does_not_multiply_transport_operations():
    handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={"layer.2": list(range(16))},
        logical_page_count_by_layer={"layer.2": 16},
        storage_page_size_by_layer={"layer.2": 16},
        remote_owner_by_layer={"layer.2": "producer"},
        transfer_mode_by_layer={"layer.2": "partial"},
    )
    spec = build_static_warm_transfer_spec(
        handoff=handoff,
        layer_name="layer.2",
        namespace_id=0,
        source_blocks_by_logical_page=dict(enumerate(range(16))),
        target_blocks_by_logical_page=dict(enumerate(range(16, 32))),
    )
    transfer = pack_static_warm_transfer(
        spec,
        {"kv": torch.zeros(32, 8, dtype=torch.uint8)},
    )
    adapter = P2PStaticWarmTransferAdapter(lambda _: None)

    execute_static_warm_transfers(adapter, [transfer])

    assert len(spec.logical_page_ids) == 16
    assert adapter.launch_count == 1


def test_producer_lifecycle_done_timeout_abort_and_retry():
    lifecycle = ProducerKVLifecycle(timeout_s=10.0)
    first = lifecycle.pin("req", {"layer.2": [1, 2]}, now=100.0)

    assert lifecycle.get("req") == first
    assert lifecycle.expire(now=109.9) == []

    retry = lifecycle.pin("req", {"layer.2": [1, 2]}, now=105.0)
    assert retry.generation == first.generation + 1
    assert lifecycle.complete("req", generation=first.generation) is None
    assert lifecycle.get("req") == retry
    assert lifecycle.abort("req", generation=retry.generation) == retry
    assert lifecycle.get("req") is None

    timed = lifecycle.pin("timed", {"layer.2": [3]}, now=200.0)
    assert lifecycle.expire(now=210.0) == [timed]
    assert lifecycle.get("timed") is None


def test_producer_retry_cannot_change_pinned_blocks():
    lifecycle = ProducerKVLifecycle()
    lifecycle.pin("req", {"layer.2": [1]}, now=0.0)

    with pytest.raises(ValueError, match="different blocks"):
        lifecycle.pin("req", {"layer.2": [2]}, now=1.0)
