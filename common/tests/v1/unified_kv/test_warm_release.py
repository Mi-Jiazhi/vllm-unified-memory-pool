# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Producer warm ownership transfer (conservation Phase 1), with fakes.

The device-level protocol is covered in tests/kernels; these tests pin the
control plane: owner binding, per-layer row marking, rejection paths, and
duplicate-notification idempotency, all without a GPU.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlPackedLayerRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
    UKV_GPU_OWNER_BIND,
    UKV_GPU_OWNER_BOUND,
    UKV_WARM_ACK,
    UKV_WARM_DONE,
    UKV_WARM_REJECT,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

# DeepSeek V4 C4A: 64-token blocks stored as 16 compressed entries per page.
_C4A_SPEC = MLAAttentionSpec(
    block_size=64,
    num_kv_heads=1,
    head_size=512,
    dtype=torch.uint8,
    compress_ratio=4,
    model_version="deepseek_v4",
)

LAYER0 = "model.layers.0.attn"
LAYER1 = "model.layers.1.attn"
PRODUCER = "producer-engine"
CONSUMER = "consumer-engine"
AGENT = "consumer-agent-rank0"

_CONSERVE_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "producer",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
    "UNIFIED_KV_PAGE_PLACEMENT": "worker",
    "UNIFIED_KV_CONSERVE_POOL": "1",
}


def _encode(prefix: bytes, payload: dict[str, Any]) -> bytes:
    return prefix + msgspec.msgpack.encode(payload)


class _FakeNixl:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes, dict[str, Any]]] = []

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        for prefix in (UKV_WARM_ACK, UKV_WARM_REJECT):
            if notif_msg.startswith(prefix):
                payload = msgspec.msgpack.decode(notif_msg[len(prefix) :])
                self.sent.append((agent_name, prefix, payload))
                return
        raise AssertionError(f"unexpected notification {notif_msg!r}")


class _FakeHost:
    def __init__(self, *, ready: bool = True, namespace_id: int = 0) -> None:
        self.ready = ready
        self.consumer_engine_id = CONSUMER
        self._namespace_id = namespace_id
        self.marks: list[tuple[int, tuple[int, ...], int, float | None]] = []
        self.installs: list[tuple[int, Any, int, Any]] = []

    def mark_pages_decode(
        self,
        prefill_request_id: int,
        logical_page_ids,
        layer_index: int = -1,
        timeout: float | None = None,
    ) -> int:
        pages = tuple(int(page) for page in logical_page_ids)
        self.marks.append((int(prefill_request_id), pages, int(layer_index), timeout))
        return len(pages)

    def mark_layers_decode(
        self, prefill_request_id: int, marks, timeout: float | None = None
    ) -> int:
        return sum(
            self.mark_pages_decode(prefill_request_id, pages, layer, timeout)
            for layer, pages in marks
            if pages
        )

    def install_request(
        self,
        prefill_request_id: int,
        block_ids,
        request_generation: int = 0,
        layer_block_ids=None,
    ) -> int:
        self.installs.append(
            (
                int(prefill_request_id),
                block_ids,
                int(request_generation),
                layer_block_ids,
            )
        )
        return 0


class _FakeWorker:
    def __init__(self, *, world_size: int = 1, tp_rank: int = 0) -> None:
        self.engine_id = PRODUCER
        self.tp_rank = tp_rank
        self.world_size = world_size
        self.device_id = 0
        self.nixl_wrapper = _FakeNixl()
        self._remote_agents = {CONSUMER: {tp_rank: AGENT}}
        self.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[LAYER0]),
                SimpleNamespace(layer_names=[LAYER1]),
            ]
        )
        self._layer_specs = {LAYER0: _C4A_SPEC, LAYER1: _C4A_SPEC}
        self.local_packed_layer_regions = {
            LAYER0: NixlPackedLayerRegion(
                layer_name=LAYER0,
                namespace_id=0,
                region_ordinal=0,
                payload_bytes=9344,
                slot_bytes=9792,
                frame_stride_bytes=9792,
                layer_offset_bytes=0,
                num_blocks=8,
            ),
            LAYER1: NixlPackedLayerRegion(
                layer_name=LAYER1,
                namespace_id=1,
                region_ordinal=1,
                payload_bytes=9344,
                slot_bytes=9792,
                frame_stride_bytes=9792,
                layer_offset_bytes=448,
                num_blocks=8,
            ),
        }
        self.kv_caches_base_addr = {PRODUCER: {tp_rank: [4096]}}
        self.releases: list[dict[str, Any]] = []

    def record_unified_kv_warm_release(self, **kwargs: Any) -> None:
        self.releases.append(kwargs)


@pytest.fixture
def conserve_env(monkeypatch):
    for key, value in _CONSERVE_ENV.items():
        monkeypatch.setenv(key, value)
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


def _negotiator(worker: _FakeWorker) -> PeerFetchNegotiator:
    return PeerFetchNegotiator(worker)


def _bind(negotiator: PeerFetchNegotiator, host: _FakeHost, *, generation: int = 5):
    negotiator._hosts[CONSUMER] = host
    negotiator._request_owners[7] = (CONSUMER, 0, generation)
    negotiator._request_generations[7] = generation


def _warm_done(**overrides) -> bytes:
    payload: dict[str, Any] = {
        "consumer_engine_id": CONSUMER,
        "consumer_tp_rank": 0,
        "expected_tp_size": 1,
        "prefill_request_id": 7,
        "request_generation": 5,
        "handoff_epoch": 2,
        "producer_request_id": "req-1",
        "pages_by_group": {0: (1, 2), 1: (2,)},
    }
    payload.update(overrides)
    return _encode(UKV_WARM_DONE, payload)


def test_warm_done_marks_each_conserved_layer(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done())

    # Per-layer marking: each conserved group maps to its own layer ordinal,
    # and the pipe command carries a short explicit timeout, not the 300s poll.
    assert host.marks == [
        (7, (1, 2), 0, 5.0),
        (7, (2,), 1, 5.0),
    ]
    assert len(worker.releases) == 1
    release = worker.releases[0]
    assert release["prefill_request_id"] == 7
    assert release["pages_by_group"] == {0: (1, 2), 1: (2,)}
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_ACK]


def test_warm_done_mark_timeout_comes_from_config(conserve_env, monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_WARM_RELEASE_TIMEOUT_MS", "1234")
    reset_unified_kv_config_cache()
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done())

    assert [mark[3] for mark in host.marks] == [1.234, 1.234]


def test_warm_done_duplicate_is_idempotent(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done())
    negotiator._handle_warm_done(_warm_done())

    assert len(host.marks) == 2  # first notification only: two layer marks
    assert len(worker.releases) == 1
    # The duplicate is still ACKed: the consumer may have lost the first one.
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [
        UKV_WARM_ACK,
        UKV_WARM_ACK,
    ]


@pytest.mark.parametrize(
    "override",
    [
        {"consumer_engine_id": "someone-else"},
        {"consumer_tp_rank": 1},
    ],
)
def test_warm_done_from_an_unroutable_sender_is_dropped(conserve_env, override):
    # An unknown engine/rank has no agent to answer, so the notification is
    # dropped silently: no marks, no release, and no reply.
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done(**override))

    assert host.marks == []
    assert worker.releases == []
    assert worker.nixl_wrapper.sent == []


def test_warm_done_generation_mismatch_is_rejected(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done(request_generation=6))

    assert host.marks == []
    assert worker.releases == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_REJECT]


def test_warm_done_straggler_for_retired_request_is_acked(conserve_env):
    """No owner binding AND no page-table rows: the request was retired.

    The warm completion is a straggler racing the retirement (terminal
    notification or the dead-peer lease); it must be ACKed for the
    consumer's pin cleanup, never rejected.
    """
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    # Routing only: no owner binding, no page-table entry for request 7.
    negotiator._hosts[CONSUMER] = host

    negotiator._handle_warm_done(_warm_done())

    assert host.marks == []
    assert host.installs == []
    assert worker.releases == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_ACK]


def test_warm_done_self_heals_missing_owner_binding(conserve_env):
    """No owner binding but rows exist: the bind retry raced the release.

    The notification carries the full binding identity, so the producer
    registers it, installs the rows, and proceeds with the marking.
    """
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    negotiator._hosts[CONSUMER] = host
    negotiator._page_table[7] = ((10, 11), (12, 13))

    negotiator._handle_warm_done(_warm_done())

    assert negotiator._request_owners[7] == (CONSUMER, 0, 5)
    assert negotiator._request_generations[7] == 5
    assert len(host.installs) == 1
    assert host.installs[0][0] == 7
    assert host.marks == [
        (7, (1, 2), 0, 5.0),
        (7, (2,), 1, 5.0),
    ]
    assert len(worker.releases) == 1
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_ACK]


def test_warm_done_self_healed_binding_survives_generation_fence(conserve_env):
    """After a self-healed binding, a WRONG identity still rejects.

    The fence must survive the new tolerant paths: only the genuinely
    conflicting case (a registered, different identity) is fatal.
    """
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    negotiator._hosts[CONSUMER] = host
    negotiator._page_table[7] = ((10, 11), (12, 13))

    negotiator._handle_warm_done(_warm_done())
    negotiator._handle_warm_done(_warm_done(request_generation=6))

    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [
        UKV_WARM_ACK,
        UKV_WARM_REJECT,
    ]


def test_warm_done_tp_size_mismatch_is_rejected(conserve_env):
    worker = _FakeWorker(world_size=2)
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done())

    assert host.marks == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_REJECT]


def test_warm_done_requires_ready_host(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost(ready=False)
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done())

    assert host.marks == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_REJECT]


def test_warm_done_unknown_group_is_rejected(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done(pages_by_group={9: (0,)}))

    assert host.marks == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_REJECT]


def test_warm_done_non_conserved_layer_is_rejected(conserve_env):
    worker = _FakeWorker()
    # A third KV group whose layer never joined the peer-fetch layer set.
    worker.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(layer_names=["model.layers.2.mlp"])
    )
    negotiator = _negotiator(worker)
    host = _FakeHost()
    _bind(negotiator, host)

    negotiator._handle_warm_done(_warm_done(pages_by_group={2: (0,)}))

    assert host.marks == []
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_REJECT]


def test_install_rows_carries_every_layer(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()

    block_ids = [[10, 11], [20, 21]]
    negotiator._install_rows(host, 7, block_ids, 5)

    assert host.installs == [(7, [[10, 11], [20, 21]], 5, [[10, 11], [20, 21]])]


def test_install_rows_rejects_ragged_layers(conserve_env):
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost()

    with pytest.raises(RuntimeError, match="page count"):
        negotiator._install_rows(host, 7, [[10, 11], [20]], 5)


def test_warm_done_legacy_single_namespace(monkeypatch):
    env = {key: value for key, value in _CONSERVE_ENV.items()}
    env["UNIFIED_KV_CONSERVE_POOL"] = "0"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    reset_unified_kv_config_cache()
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    host = _FakeHost(namespace_id=1)
    _bind(negotiator, host)

    # The legacy path marks the negotiated namespace across the whole row and
    # still rejects a completion spanning several namespaces.
    negotiator._handle_warm_done(_warm_done(pages_by_group={1: (3, 4)}))
    assert host.marks == [(7, (3, 4), -1, 5.0)]


def test_initial_handoff_done_without_conservation_does_not_require_host(
    monkeypatch,
):
    env = {key: value for key, value in _CONSERVE_ENV.items()}
    env["UNIFIED_KV_CONSERVE_POOL"] = "0"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    reset_unified_kv_config_cache()
    worker = _FakeWorker()
    negotiator = _negotiator(worker)
    negotiator._hosts.pop(CONSUMER, None)
    payload = _warm_done(
        pages_by_group={0: (1,), 1: (2,), 2: (7,)},
        decode_owned_pages_by_group={0: (1,), 1: (2,)},
    )

    negotiator._handle_warm_done(payload)

    assert len(worker.releases) == 1
    assert worker.releases[0]["pages_by_group"] == {
        0: (1,),
        1: (2,),
        2: (7,),
    }
    assert worker.releases[0]["decode_owned_pages_by_group"] == {
        0: (1,),
        1: (2,),
    }
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [UKV_WARM_ACK]

    negotiator._handle_warm_done(
        _warm_done(pages_by_group={0: (1,), 1: (2,)}, handoff_epoch=3)
    )
    assert [prefix for _, prefix, _ in worker.nixl_wrapper.sent] == [
        UKV_WARM_ACK,
        UKV_WARM_REJECT,
    ]


def test_warm_pins_block_eviction_until_ack():
    """A pinned warm page is never a victim nor an incoming page."""
    from vllm.v1.unified_kv.warm_pins import (
        register_warm_pins,
        release_warm_pins,
        warm_pin_keys,
    )
    from vllm.v1.unified_kv.worker_lru import WorkerKVLRU

    register_warm_pins("req-1", 3, {2: (80, 81)})
    try:
        keys = warm_pin_keys(layer_name="layer.0", group_idx=2)
        assert keys == {
            ("req-1", 3, "layer.0", 2, 80),
            ("req-1", 3, "layer.0", 2, 81),
        }
        assert warm_pin_keys(layer_name="layer.0", group_idx=1) == frozenset()

        # Page 80 is pinned but currently remote (-1), as it would be if the
        # warm transfer had not landed yet; every other page is resident.
        block_row = [10 + i for i in range(96)]
        block_row[80] = -1
        lru = WorkerKVLRU()
        lru.sync_row(
            request_id="req-1",
            request_generation=3,
            layer_name="layer.0",
            group_idx=2,
            block_row=block_row,
            prompt_len=96 * 16,
            tokens_per_page=16,
            access_step=1,
        )
        # With the warm pin, page 80 must stay put: it may not be a victim,
        # and as a miss it may only be served transiently.
        pinned = [key[4] for key in keys]
        remaps, fallback = lru.plan(
            request_id="req-1",
            request_generation=3,
            layer_name="layer.0",
            group_idx=2,
            miss_page_ids=[80, 94, 95],
            selected_page_ids=[],
            access_step=2,
            pinned_page_ids=pinned,
        )
        assert 80 in fallback
        assert all(remap.victim_logical_page_id != 80 for remap in remaps)
    finally:
        release_warm_pins("req-1")
    assert warm_pin_keys(layer_name="layer.0", group_idx=2) == frozenset()


def test_owner_bind_waits_for_page_table_rows(conserve_env):
    """A bind without installed rows must not be ACKed as bound."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.unified_kv_mps_worker import (
        UKV_GPU_OWNER_BIND,
        UKV_GPU_OWNER_BOUND,
    )

    worker = _FakeWorker()
    # The fake nixl wrapper only knows warm prefixes; teach it the owner one.
    prefixes = worker.nixl_wrapper.sent

    class _Nixl:
        def send_notif(self, agent_name, notif_msg):
            prefixes.append((agent_name, notif_msg[:17], notif_msg))

    worker.nixl_wrapper = _Nixl()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    negotiator._hosts[CONSUMER] = host

    bind = _encode(
        UKV_GPU_OWNER_BIND,
        {
            "consumer_engine_id": CONSUMER,
            "consumer_tp_rank": 0,
            "consumer_tp_size": 1,
            "bindings": [{"prefill_request_id": 7, "request_generation": 5}],
        },
    )
    negotiator._handle_owner_bind(bind)

    # No rows in the shadow table: the id must stay unbound and uninstalled.
    assert 7 not in negotiator._request_owners
    assert host.installs == []
    assert host.marks == []
    assert len(prefixes) == 1
    _, _, raw = prefixes[0]
    assert raw.startswith(UKV_GPU_OWNER_BOUND)
    import msgspec as _msgspec

    payload = _msgspec.msgpack.decode(raw[len(UKV_GPU_OWNER_BOUND) :])
    assert payload["bindings"] == []

    # Once the scheduler's update lands, a rebind installs and is accepted.
    negotiator._page_table[7] = [[10, 11], [20, 21]]
    negotiator._handle_owner_bind(bind)
    assert 7 in negotiator._request_owners
    assert host.installs == [(7, [[10, 11], [20, 21]], 5, [[10, 11], [20, 21]])]
    payload = _msgspec.msgpack.decode(prefixes[1][2][len(UKV_GPU_OWNER_BOUND) :])
    assert payload["bindings"] == [{"prefill_request_id": 7, "request_generation": 5}]

    # A delayed retry must not restore rows already changed by writeback.
    negotiator._handle_owner_bind(bind)
    assert len(host.installs) == 1
    repeated = _msgspec.msgpack.decode(prefixes[2][2][len(UKV_GPU_OWNER_BOUND) :])
    assert repeated == payload


def test_owner_bind_withheld_until_export_finishes(conserve_env):
    """A handoff export holds the binding: nothing is owned until it ends."""
    from vllm.v1.unified_kv.export_gate import (
        get_handoff_export_gate,
        reset_handoff_export_gate,
    )

    reset_handoff_export_gate()
    worker = _FakeWorker()
    sent: list[dict[str, Any]] = []

    class _Nixl:
        def send_notif(self, agent_name, notif_msg):
            assert notif_msg.startswith(UKV_GPU_OWNER_BOUND)
            sent.append(msgspec.msgpack.decode(notif_msg[len(UKV_GPU_OWNER_BOUND) :]))

    worker.nixl_wrapper = _Nixl()
    negotiator = _negotiator(worker)
    host = _FakeHost()
    negotiator._hosts[CONSUMER] = host
    rows = [[10, 11], [20, 21]]
    # The hold travels with the page-table install.
    negotiator.apply_page_table_updates({7: rows}, (), {7: "req-1"})
    bind = _encode(
        UKV_GPU_OWNER_BIND,
        {
            "consumer_engine_id": CONSUMER,
            "consumer_tp_rank": 0,
            "consumer_tp_size": 1,
            "bindings": [{"prefill_request_id": 7, "request_generation": 5}],
        },
    )
    bound = [{"prefill_request_id": 7, "request_generation": 5}]
    try:
        gate = get_handoff_export_gate()
        for step in ("expected", "in_flight"):
            if step == "in_flight":
                assert gate.start("req-1")
            negotiator._handle_owner_bind(bind)
            assert 7 not in negotiator._request_owners
            assert 7 not in negotiator._request_generations
            assert host.installs == []
            assert sent[-1]["bindings"] == []

        gate.finish("req-1")
        negotiator._handle_owner_bind(bind)
        assert negotiator._request_owners[7] == (CONSUMER, 0, 5)
        assert [install[0] for install in host.installs] == [7]
        assert sent[-1]["bindings"] == bound

        # Retirement forgets the hold.
        host.remove_request = lambda prefill_request_id: None
        negotiator.apply_page_table_updates({}, (7,))
        assert gate.state("req-1") is None
    finally:
        reset_handoff_export_gate()
