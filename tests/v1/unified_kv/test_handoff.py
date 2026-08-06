# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import torch

from vllm.v1.unified_kv.handoff import (
    UNIFIED_KV_HANDOFF_PARAM,
    UnifiedKVRequestHandoff,
    build_unified_kv_request_handoff,
    coerce_unified_kv_request_handoff,
    get_unified_kv_request_handoff,
    with_unified_kv_request_handoff,
)
from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageCandidate


def test_handoff_serialization_and_layer_identity():
    csa_layer = "model.layers.2.self_attn"
    hca_layer = "model.layers.3.self_attn"
    indexer_layer = "model.layers.2.self_attn.indexer.k_cache"
    candidate = UnifiedKVWarmPageCandidate(
        request_id="req",
        layer_name=csa_layer,
        compressed_topk_indices=torch.tensor([0, 16, 32]),
        storage_page_size=16,
        prompt_logical_pages=4,
    )
    policies = {
        csa_layer: UnifiedKVLayerPolicy(
            layer_name=csa_layer,
            enabled=True,
            transfer_mode="partial",
            warm_policy="score_topk",
            local_page_budget=2,
        ),
        hca_layer: UnifiedKVLayerPolicy(
            layer_name=hca_layer,
            enabled=True,
            transfer_mode="full",
        ),
        indexer_layer: UnifiedKVLayerPolicy(
            layer_name=indexer_layer,
            enabled=True,
            transfer_mode="full",
        ),
    }
    handoff = build_unified_kv_request_handoff(
        request_id="req",
        candidates={csa_layer: candidate},
        layer_policies=policies,
        logical_page_count_by_layer={
            csa_layer: 4,
            hca_layer: 2,
            indexer_layer: 3,
        },
        storage_page_size_by_layer={
            csa_layer: 16,
            hca_layer: 256,
            indexer_layer: 64,
        },
        remote_owner_by_layer={csa_layer: "producer-rank-0"},
    )

    payload = msgspec.msgpack.encode(handoff)
    decoded = msgspec.msgpack.decode(
        payload,
        type=UnifiedKVRequestHandoff,
    )

    assert decoded.request_id == "req"
    assert decoded.warm_pages_by_layer[csa_layer] == [0, 1]
    assert decoded.warm_pages_by_layer[hca_layer] == [0, 1]
    assert decoded.warm_pages_by_layer[indexer_layer] == [0, 1, 2]
    assert decoded.transfer_mode_by_layer[csa_layer] == "partial"
    assert decoded.transfer_mode_by_layer[hca_layer] == "full"
    assert decoded.transfer_mode_by_layer[indexer_layer] == "full"
    assert decoded.remote_owner_by_layer[csa_layer] == "producer-rank-0"
    assert decoded.remote_owner_by_layer[hca_layer] is None


def test_handoff_schema_has_no_lserve_fields():
    assert all(
        "lserve" not in field_name.lower()
        for field_name in UnifiedKVRequestHandoff.__struct_fields__
    )


def test_handoff_connector_param_round_trip():
    handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={"layer.2": [1, 3]},
        logical_page_count_by_layer={"layer.2": 4},
        storage_page_size_by_layer={"layer.2": 16},
        remote_owner_by_layer={"layer.2": "producer"},
        transfer_mode_by_layer={"layer.2": "partial"},
    )

    params = with_unified_kv_request_handoff(
        {"do_remote_prefill": True},
        handoff,
    )

    assert UNIFIED_KV_HANDOFF_PARAM in params
    assert get_unified_kv_request_handoff(params, request_id="req") == handoff
    assert coerce_unified_kv_request_handoff(msgspec.msgpack.encode(handoff)) == handoff
