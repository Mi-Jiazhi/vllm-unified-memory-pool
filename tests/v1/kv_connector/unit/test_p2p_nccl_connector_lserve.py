# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from vllm.lserve.attn_config import SpAttnConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector,
    P2pNcclConnectorMetadata,
)
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.lserve_kv_cache import (
    build_lserve_dual_kv_cache_groups,
    make_lserve_streaming_cache_key,
)

from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test


def _make_lserve_kv_cache_config() -> KVCacheConfig:
    """Build a minimal dual-group LServe KV cache config for connector tests."""
    layer_names = ["layers.0"]
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=layer_names,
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


def _make_local_model_dir(tmp_path: Path) -> str:
    """Create a minimal local HF config so tests stay offline-safe."""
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


def _make_raw_pages(num_blocks: int, page_size: int, offset: int) -> torch.Tensor:
    """Create a deterministic int8 raw page buffer with unique page contents."""
    values = (torch.arange(num_blocks * page_size, dtype=torch.int16) + offset) % 101
    return values.to(torch.int8).contiguous()


@dataclass
class _FakeLayer:
    """Provide the `kv_cache` attribute expected by the connector."""

    kv_cache: torch.Tensor


@dataclass
class _FakeForwardContext:
    """Provide the worker forward-context fields used by `start_load_kv`."""

    attn_metadata: object
    no_compile_layers: dict[str, _FakeLayer]


class _FakeP2PEngine:
    """Store sent tensors in-memory and replay them to the consumer."""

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
        """Match the real engine's interface without asynchronous work."""


def test_build_connector_meta_preserves_all_lserve_group_block_ids(
    tmp_path: Path,
) -> None:
    """Ensure scheduler metadata retains retrieval and streaming block IDs."""
    kv_cache_config = _make_lserve_kv_cache_config()
    vllm_config = create_vllm_config(
        model=_make_local_model_dir(tmp_path),
        kv_connector="P2pNcclConnector",
        kv_role="kv_producer",
    )
    connector = P2pNcclConnector(
        vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id="req-1",
                prompt_token_ids=[1, 2, 3, 4],
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                block_ids=([1, 3], [0, 2]),
                num_computed_tokens=0,
                lora_request=None,
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={"req-1": 4},
        total_num_scheduled_tokens=4,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0, 0],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    metadata = connector.build_connector_meta(scheduler_output)

    assert isinstance(metadata, P2pNcclConnectorMetadata)
    assert len(metadata.requests) == 1
    request = metadata.requests[0]
    assert request.get_group_block_ids(0).tolist() == [1, 3]
    assert request.get_group_block_ids(1).tolist() == [0, 2]
    assert request.total_num_blocks == 4


def test_lserve_raw_pages_roundtrip_between_producer_and_consumer(
    tmp_path: Path,
) -> None:
    """Verify producer send and consumer load preserve LServe raw pages."""
    kv_cache_config = _make_lserve_kv_cache_config()
    producer_config = create_vllm_config(
        model=_make_local_model_dir(tmp_path / "producer_model"),
        kv_connector="P2pNcclConnector",
        kv_role="kv_producer",
    )
    consumer_config = create_vllm_config(
        model=_make_local_model_dir(tmp_path / "consumer_model"),
        kv_connector="P2pNcclConnector",
        kv_role="kv_consumer",
    )
    producer = P2pNcclConnector(
        producer_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )
    consumer = P2pNcclConnector(
        consumer_config,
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
    producer.bind_connector_metadata(metadata)
    consumer.bind_connector_metadata(metadata)

    retrieval_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs["layers.0"]
    streaming_spec = kv_cache_config.kv_cache_groups[1].kv_cache_spec.kv_cache_specs["layers.0"]
    producer_retrieval = _make_raw_pages(4, retrieval_spec.page_size_bytes, offset=7)
    producer_streaming = _make_raw_pages(4, streaming_spec.page_size_bytes, offset=29)
    consumer_retrieval = torch.zeros_like(producer_retrieval)
    consumer_streaming = torch.zeros_like(producer_streaming)
    streaming_cache_key = make_lserve_streaming_cache_key("layers.0")

    producer.bind_kv_cache_raw_tensors({streaming_cache_key: producer_streaming})
    consumer.bind_kv_cache_raw_tensors({streaming_cache_key: consumer_streaming})

    producer.save_kv_layer("layers.0", producer_retrieval, attn_metadata=object())

    forward_context = _FakeForwardContext(
        attn_metadata=object(),
        no_compile_layers={"layers.0": _FakeLayer(kv_cache=consumer_retrieval)},
    )
    consumer.start_load_kv(forward_context)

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
