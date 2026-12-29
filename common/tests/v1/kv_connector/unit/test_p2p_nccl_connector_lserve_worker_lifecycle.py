# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

import vllm.v1.worker.kv_connector_model_runner_mixin as mixin_module
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector,
    P2pNcclConnectorMetadata,
)
from vllm.lserve.attn_config import SpAttnConfig
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.lserve_kv_cache import (
    build_lserve_dual_kv_cache_groups,
    make_lserve_streaming_cache_key,
)
from vllm.v1.worker.kv_connector_model_runner_mixin import (
    KVConnectorModelRunnerMixin,
)

from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test


def _make_local_model_dir(tmp_path: Path) -> str:
    """Create a minimal local HF config so worker tests stay offline-safe."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "max_position_embeddings": 128,
            }
        ),
        encoding="utf-8",
    )
    return str(tmp_path)


def _make_lserve_kv_cache_config() -> KVCacheConfig:
    """Build a minimal LServe dual-group cache config for lifecycle tests."""
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=["layers.0"],
        sp_attn_config=SpAttnConfig(
            num_layers=1,
            num_kv_heads=2,
            full_attention_heads=torch.tensor([[1, 0]], dtype=torch.int32),
        ),
        block_size=4,
        head_dim=2,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="dense",
    )
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[retrieval_group, streaming_group],
        lserve_group_pairs={0: 1},
    )


def _make_scheduler_output(
    metadata: P2pNcclConnectorMetadata,
    finished_req_ids: set[str] | None = None,
) -> SchedulerOutput:
    """Build the minimal scheduler output required by the mixin context."""
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=finished_req_ids or set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=metadata,
    )


def _make_raw_pages(num_blocks: int, page_size: int, offset: int) -> torch.Tensor:
    """Create deterministic int8 page-packed raw cache contents."""
    values = (torch.arange(num_blocks * page_size, dtype=torch.int16) + offset) % 113
    return values.to(torch.int8).contiguous()


@dataclass
class _FakeLayer:
    """Provide the `kv_cache` attribute expected by worker-side loading."""

    kv_cache: torch.Tensor


@dataclass
class _FakeForwardContext:
    """Provide the forward-context fields used by worker-side loading."""

    attn_metadata: object
    no_compile_layers: dict[str, _FakeLayer]


class _FakeP2PEngine:
    """Store sent tensors in memory and replay them to the consumer."""

    def __init__(self, storage: dict[tuple[str, str], torch.Tensor]) -> None:
        self.storage = storage

    def send_tensor(
        self,
        tensor_id: str,
        tensor: torch.Tensor,
        remote_address: str | None = None,
    ) -> bool:
        assert remote_address is not None
        self.storage[(remote_address, tensor_id)] = tensor.clone()
        return True

    def recv_tensor(
        self,
        tensor_id: str,
        remote_address: str | None = None,
    ) -> torch.Tensor | None:
        assert remote_address is not None
        tensor = self.storage.get((remote_address, tensor_id))
        return None if tensor is None else tensor.clone()

    def wait_for_sent(self) -> None:
        """Match the real engine interface without background transfers."""


def test_lserve_worker_lifecycle_through_kv_connector_mixin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the LServe worker save/load lifecycle through the mixin."""
    kv_cache_config = _make_lserve_kv_cache_config()
    producer = P2pNcclConnector(
        create_vllm_config(
            model=_make_local_model_dir(tmp_path / "producer_model"),
            kv_connector="P2pNcclConnector",
            kv_role="kv_producer",
        ),
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )
    consumer = P2pNcclConnector(
        create_vllm_config(
            model=_make_local_model_dir(tmp_path / "consumer_model"),
            kv_connector="P2pNcclConnector",
            kv_role="kv_consumer",
        ),
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )

    storage: dict[tuple[str, str], torch.Tensor] = {}
    producer.p2p_nccl_engine = _FakeP2PEngine(storage)
    consumer.p2p_nccl_engine = _FakeP2PEngine(storage)
    producer.parse_request_id = lambda request_id, is_prefill=True: ("peer", 9000)
    consumer.parse_request_id = lambda request_id, is_prefill=True: ("peer", 9000)

    metadata = P2pNcclConnectorMetadata()
    metadata.add_request(
        request_id="req-1",
        token_ids=[1, 2, 3, 4],
        block_ids=([1, 3], [0, 2]),
        block_size=4,
    )
    producer_output = _make_scheduler_output(metadata, finished_req_ids={"req-1"})
    consumer_output = _make_scheduler_output(metadata, finished_req_ids={"req-1"})

    retrieval_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs[
        "layers.0"
    ]
    streaming_spec = kv_cache_config.kv_cache_groups[1].kv_cache_spec.kv_cache_specs[
        "layers.0"
    ]
    producer_retrieval = _make_raw_pages(4, retrieval_spec.page_size_bytes, offset=5)
    producer_streaming = _make_raw_pages(4, streaming_spec.page_size_bytes, offset=41)
    consumer_retrieval = torch.zeros_like(producer_retrieval)
    consumer_streaming = torch.zeros_like(producer_streaming)
    streaming_cache_key = make_lserve_streaming_cache_key("layers.0")

    producer.bind_kv_cache_raw_tensors({streaming_cache_key: producer_streaming})
    consumer.bind_kv_cache_raw_tensors({streaming_cache_key: consumer_streaming})
    producer.get_finished = lambda finished_req_ids: (set(finished_req_ids), None)
    consumer.get_finished = lambda finished_req_ids: (None, set(finished_req_ids))

    monkeypatch.setattr(mixin_module, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        mixin_module,
        "get_forward_context",
        lambda: _FakeForwardContext(
            attn_metadata=object(),
            no_compile_layers={"layers.0": _FakeLayer(kv_cache=consumer_retrieval)},
        ),
    )

    monkeypatch.setattr(mixin_module, "get_kv_transfer_group", lambda: producer)
    with KVConnectorModelRunnerMixin._get_kv_connector_output(
        producer_output,
    ) as producer_connector_output:
        producer.save_kv_layer(
            "layers.0",
            producer_retrieval,
            attn_metadata=object(),
        )
    assert producer_connector_output.finished_sending == {"req-1"}
    assert producer._connector_metadata is None

    monkeypatch.setattr(mixin_module, "get_kv_transfer_group", lambda: consumer)
    with KVConnectorModelRunnerMixin._get_kv_connector_output(
        consumer_output,
    ) as consumer_connector_output:
        pass
    assert consumer_connector_output.finished_recving == {"req-1"}
    assert consumer._connector_metadata is None

    producer_retrieval_pages = producer_retrieval.view(-1, retrieval_spec.page_size_bytes)
    consumer_retrieval_pages = consumer_retrieval.view(-1, retrieval_spec.page_size_bytes)
    producer_streaming_pages = producer_streaming.view(-1, streaming_spec.page_size_bytes)
    consumer_streaming_pages = consumer_streaming.view(-1, streaming_spec.page_size_bytes)

    assert torch.equal(consumer_retrieval_pages[1], producer_retrieval_pages[1])
    assert torch.equal(consumer_retrieval_pages[3], producer_retrieval_pages[3])
    assert torch.equal(consumer_streaming_pages[0], producer_streaming_pages[0])
    assert torch.equal(consumer_streaming_pages[2], producer_streaming_pages[2])
    assert torch.count_nonzero(consumer_retrieval_pages[0]) == 0
    assert torch.count_nonzero(consumer_streaming_pages[1]) == 0
