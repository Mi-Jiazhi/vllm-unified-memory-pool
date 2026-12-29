# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Part A0 / D7: producer-side KV-block pinning until decode completes.

These tests cover the P2pNcclConnector contract that, under LServe Unified KV,
the producer defers freeing a request's KV blocks (``request_finished`` returns
``delay_free_blocks=True``) and only releases them from ``get_finished`` once the
decode side notifies completion or the send timeout backstop fires.
"""

import json
from pathlib import Path

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector,
    P2pNcclConnectorMetadata,
)
from vllm.lserve.attn_config import SpAttnConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.lserve_kv_cache import build_lserve_dual_kv_cache_groups
from vllm.v1.outputs import KVConnectorOutput

from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test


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


def _make_lserve_kv_cache_config() -> KVCacheConfig:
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


class _FakeRequest:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id


class _FakeHostEngine:
    """In-memory stand-in for P2pNcclEngine host control plane.

    Models ``send_host_tensor`` / ``pop_recv_tensor`` as a per-address mailbox
    plus a local inbox keyed by tensor_id (what ``pop_recv_tensor`` drains).
    """

    def __init__(
        self,
        name: str,
        mailboxes: dict[str, dict[str, torch.Tensor]],
        *,
        fail_send: bool = False,
    ):
        self._name = name
        self._mailboxes = mailboxes
        self._mailboxes.setdefault(name, {})
        self._fail_send = fail_send

    def send_host_tensor(self, tensor_id, tensor, remote_address) -> bool:
        if self._fail_send:
            return False
        # Deliver into the remote address' inbox.
        self._mailboxes.setdefault(remote_address, {})[tensor_id] = tensor.clone()
        return True

    def pop_recv_tensor(self, tensor_id):
        inbox = self._mailboxes.get(self._name, {})
        return inbox.pop(tensor_id, None)

    def get_finished(self, finished_req_ids, no_compile_layers):
        return None, None

    def wait_for_sent(self) -> None:
        pass


def _make_connector(tmp_path: Path, role_str: str) -> P2pNcclConnector:
    cfg = create_vllm_config(
        model=_make_local_model_dir(tmp_path / f"{role_str}_model"),
        kv_connector="P2pNcclConnector",
        kv_role=role_str,
    )
    # Build with SCHEDULER role to avoid worker init; we drive methods directly.
    return P2pNcclConnector(
        cfg,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=_make_lserve_kv_cache_config(),
    )


@pytest.fixture(autouse=True)
def _enable_unified_kv(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LSERVE_UNIFIED_KV", "1")
    monkeypatch.setenv("LSERVE_UNIFIED_KV_FETCH_MODE", "host")


def _register_producer_request(producer: P2pNcclConnector, request_id: str) -> None:
    """Simulate the producer learning a request at handoff."""
    meta = P2pNcclConnectorMetadata()
    meta.add_request(
        request_id=request_id,
        token_ids=[1, 2, 3, 4],
        block_ids=([1, 3], [0, 2]),
        block_size=4,
    )
    producer._lserve_fetch_requests[request_id] = meta.requests[0]


def test_producer_delays_free_and_keeps_snapshot(tmp_path: Path) -> None:
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    producer = _make_connector(tmp_path, "kv_producer")
    producer.p2p_nccl_engine = _FakeHostEngine("prefill", mailboxes)

    _register_producer_request(producer, "req-1")
    delay_free, params = producer.request_finished(_FakeRequest("req-1"), [1, 3])

    # Producer must pin: delay-free requested, snapshot retained, pending tracked.
    assert delay_free is True
    assert params is None
    assert "req-1" in producer._lserve_fetch_requests
    assert "req-1" in producer._lserve_pending_send


def test_producer_releases_on_decode_done(tmp_path: Path) -> None:
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    producer = _make_connector(tmp_path, "kv_producer")
    producer.p2p_nccl_engine = _FakeHostEngine("prefill", mailboxes)
    producer.parse_request_id = lambda rid, is_prefill=True: ("decode", 9000)

    _register_producer_request(producer, "req-1")
    producer.request_finished(_FakeRequest("req-1"), [1, 3])

    # No decode-done yet, no timeout -> not released.
    sending, _ = producer.get_finished(set())
    assert not (sending or set())
    assert "req-1" in producer._lserve_pending_send

    # Deliver a decode-done notification into the producer ("prefill") inbox.
    done_tid = producer._make_lserve_decode_done_tensor_id("req-1")
    mailboxes.setdefault("prefill", {})[done_tid] = torch.ones(1, dtype=torch.int32)

    sending, _ = producer.get_finished(set())
    assert sending == {"req-1"}
    # Released: snapshot dropped, pending cleared.
    assert "req-1" not in producer._lserve_pending_send
    assert "req-1" not in producer._lserve_fetch_requests


def test_producer_worker_tracks_pending_send_from_metadata(
    tmp_path: Path,
) -> None:
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    producer = _make_connector(tmp_path, "kv_producer")
    producer._role = KVConnectorRole.WORKER
    producer.p2p_nccl_engine = _FakeHostEngine("prefill", mailboxes)
    producer.parse_request_id = lambda rid, is_prefill=True: ("decode", 9000)

    meta = P2pNcclConnectorMetadata()
    meta.add_request(
        request_id="req-1",
        token_ids=[1, 2, 3, 4],
        block_ids=([1, 3], [0, 2]),
        block_size=4,
    )
    producer.bind_connector_metadata(meta)

    assert "req-1" in producer._lserve_pending_send

    done_tid = producer._make_lserve_decode_done_tensor_id("req-1")
    mailboxes.setdefault("prefill", {})[done_tid] = torch.ones(1, dtype=torch.int32)
    sending, _ = producer.get_finished(set())

    assert sending == {"req-1"}
    assert "req-1" not in producer._lserve_pending_send


def test_scheduler_drops_lserve_state_on_finished_sending(tmp_path: Path) -> None:
    producer = _make_connector(tmp_path, "kv_producer")
    producer._lserve_pk_slots_by_request["req-1"] = (0, 1)
    producer._lserve_pk_request_by_slot[0] = "req-1"
    producer._lserve_pending_send["req-1"] = 123.0
    _register_producer_request(producer, "req-1")

    output = KVConnectorOutput(finished_sending={"req-1"})
    producer.update_connector_output(output)

    assert "req-1" not in producer._lserve_pk_slots_by_request
    assert 0 not in producer._lserve_pk_request_by_slot
    assert "req-1" not in producer._lserve_pending_send
    assert "req-1" not in producer._lserve_fetch_requests


def test_producer_releases_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LSERVE_UNIFIED_KV_SEND_TIMEOUT", "0")  # immediate backstop
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    producer = _make_connector(tmp_path, "kv_producer")
    producer.p2p_nccl_engine = _FakeHostEngine("prefill", mailboxes)

    _register_producer_request(producer, "req-1")
    producer.request_finished(_FakeRequest("req-1"), [1, 3])

    # With a zero timeout, the very next get_finished releases on the backstop.
    sending, _ = producer.get_finished(set())
    assert sending == {"req-1"}
    assert "req-1" not in producer._lserve_pending_send


def test_decode_sends_done_notification(tmp_path: Path) -> None:
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    decode = _make_connector(tmp_path, "kv_consumer")
    decode.p2p_nccl_engine = _FakeHostEngine("decode", mailboxes)
    decode.parse_request_id = lambda rid, is_prefill=True: ("prefill", 9000)

    sending, recving = decode.get_finished({"req-1"})

    # Decode does not delay-free; it notifies the producer's inbox.
    done_tid = decode._make_lserve_decode_done_tensor_id("req-1")
    # remote address = "prefill:" + (9000 + rank); rank 0 on SCHEDULER role.
    delivered = any(
        done_tid in inbox for addr, inbox in mailboxes.items() if addr != "decode"
    )
    assert delivered
    # Finished request cleanup drops the local notification dedup state.
    assert "req-1" not in decode._lserve_decode_done_notified


def test_decode_done_send_failure_does_not_mark_notified(tmp_path: Path) -> None:
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    decode = _make_connector(tmp_path, "kv_consumer")
    decode.p2p_nccl_engine = _FakeHostEngine(
        "decode",
        mailboxes,
        fail_send=True,
    )
    decode.parse_request_id = lambda rid, is_prefill=True: ("prefill", 9000)

    decode.get_finished({"req-1"})

    done_tid = decode._make_lserve_decode_done_tensor_id("req-1")
    assert all(done_tid not in inbox for inbox in mailboxes.values())
    assert "req-1" not in decode._lserve_decode_done_notified


def test_non_unified_kv_does_not_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LSERVE_UNIFIED_KV", "0")
    mailboxes: dict[str, dict[str, torch.Tensor]] = {}
    producer = _make_connector(tmp_path, "kv_producer")
    producer.p2p_nccl_engine = _FakeHostEngine("prefill", mailboxes)

    _register_producer_request(producer, "req-1")
    delay_free, _ = producer.request_finished(_FakeRequest("req-1"), [1, 3])

    # Unified KV disabled -> legacy behavior: no pinning, snapshot dropped.
    assert delay_free is False
    assert "req-1" not in producer._lserve_pending_send
    assert "req-1" not in producer._lserve_fetch_requests
