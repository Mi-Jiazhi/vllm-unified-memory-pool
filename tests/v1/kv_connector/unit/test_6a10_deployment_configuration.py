# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration checks for the Milestone 6a.10 deployment assumptions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.config.vllm import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def _make_nixl_scheduler(
    extra_config: dict[str, object] | None = None,
) -> NixlPullConnectorScheduler:
    """Build a NIXL scheduler without constructing a model configuration."""
    kv_transfer_config = SimpleNamespace(
        kv_buffer_device="cpu",
        get_from_extra_config=lambda key, default: (extra_config or {}).get(
            key, default
        ),
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        parallel_config=SimpleNamespace(data_parallel_index=0, tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        kv_transfer_config=kv_transfer_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    return NixlPullConnectorScheduler(vllm_config, "test-engine", kv_cache_config)


def _finished_decode_request() -> SimpleNamespace:
    return SimpleNamespace(
        request_id="decode-request",
        kv_transfer_params={
            "do_remote_prefill": False,
            "do_remote_decode": False,
        },
        status=RequestStatus.FINISHED_STOPPED,
        num_computed_tokens=48,
    )


def test_bidirectional_kv_xfer_defaults_to_disabled():
    scheduler = _make_nixl_scheduler()

    assert scheduler.is_bidirectional_kv_xfer_enabled is False


def test_disabled_bidirectional_kv_xfer_does_not_read_decode_block_ids():
    """The disabled D-side path must return before inspecting block IDs."""

    scheduler = _make_nixl_scheduler()
    request = _finished_decode_request()

    class BlockIdsMustNotBeRead:
        def __bool__(self):
            raise AssertionError("disabled path inspected block_ids")

        def __iter__(self):
            raise AssertionError("disabled path inspected block_ids")

        def __len__(self):
            raise AssertionError("disabled path inspected block_ids")

    assert scheduler.request_finished(request, BlockIdsMustNotBeRead()) == (
        False,
        None,
    )
    assert scheduler._reqs_need_send == {}


def test_enabled_bidirectional_kv_xfer_exports_block_ids_in_order():
    scheduler = _make_nixl_scheduler(
        {"bidirectional_kv_xfer": True, "kv_recompute_threshold": 0}
    )
    request = _finished_decode_request()
    block_ids = ([9, 2, 17],)

    delay_free, params = scheduler.request_finished(request, block_ids)

    assert delay_free is True
    assert params is not None
    assert params["remote_block_ids"] == block_ids
    assert params["remote_num_tokens"] == request.num_computed_tokens


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer"),
        KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
        ),
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                    {
                        "kv_connector": "SimpleCPUOffloadConnector",
                        "kv_role": "kv_both",
                    },
                ]
            },
        ),
    ],
    ids=["nixl", "cpu-offload", "multi-connector"],
)
def test_return_routed_experts_is_incompatible_with_kv_connectors(
    kv_transfer_config: KVTransferConfig,
):
    """Routed-expert capture cannot share slot-indexed KV connector state."""
    config = object.__new__(VllmConfig)
    config.model_config = SimpleNamespace(
        enable_return_routed_experts=True,
        is_moe=False,
        verify_with_parallel_config=lambda _: None,
        verify_dual_chunk_attention_config=lambda _: None,
    )
    config.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        is_moe_model=False,
    )
    config.load_config = SimpleNamespace()
    config.kv_transfer_config = kv_transfer_config
    config.performance_mode = "balanced"

    with (
        patch.object(VllmConfig, "try_verify_and_update_config"),
        pytest.raises(ValueError, match="incompatible with KV connectors"),
    ):
        VllmConfig.__post_init__(config)


def test_engine_args_routed_experts_default_is_disabled():
    assert EngineArgs.enable_return_routed_experts is False


def test_engine_args_can_enable_routed_experts():
    args = EngineArgs(enable_return_routed_experts=True)

    assert args.enable_return_routed_experts is True


def test_nixl_only_configuration_has_no_cpu_offload_connector():
    config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"bidirectional_kv_xfer": False},
    )

    assert config.kv_connector == "NixlConnector"
    assert "connectors" not in config.kv_connector_extra_config
    assert "cpu_bytes_to_use" not in config.kv_connector_extra_config


def test_multi_connector_explicitly_contains_cpu_offload():
    """CPU/GPU positional pairing is only reachable through MultiConnector."""
    config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "SimpleCPUOffloadConnector",
                    "kv_role": "kv_both",
                },
            ]
        },
    )

    assert config.kv_connector == "MultiConnector"
    children = config.kv_connector_extra_config["connectors"]
    assert [child["kv_connector"] for child in children] == [
        "NixlConnector",
        "SimpleCPUOffloadConnector",
    ]
