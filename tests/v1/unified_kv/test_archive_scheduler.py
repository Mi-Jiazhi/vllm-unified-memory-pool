# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import replace
from queue import Queue
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.unified_kv.test_archive_worker import Event, Network, Stream, make_worker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    archive_scheduler as archive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import archive_worker as aw
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.archive import ArchivePage, ArchivePlan
from vllm.v1.unified_kv.handoff import (
    UnifiedKVRequestHandoff,
    with_unified_kv_request_handoff,
)


def _request(request_id, tokens, generation=3, salt="conversation"):
    return Request(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        request_generation=generation,
        cache_salt=salt,
        block_hasher=get_request_block_hasher(4, sha256),
    )


def _block(block_id):
    return KVCacheBlock(block_id, ref_cnt=int(block_id > 0), is_null=block_id == 0)


def _cache_config():
    return KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full"],
                FullAttentionSpec(
                    block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float16
                ),
            ),
            KVCacheGroupSpec(
                ["window"],
                SlidingWindowSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=8,
                    dtype=torch.float16,
                    sliding_window=5,
                ),
            ),
        ],
    )


class MockAllocator:
    def __init__(self):
        self.enable_caching = True
        self.use_eagle = False
        self.max_model_len = 64
        self.coordinator = SimpleNamespace(
            block_pool=SimpleNamespace(
                hash_block_size=4,
                prefix_cache_quota_evictions=0,
                _cached_block_count_total=lambda: 0,
                pending_free_refs={},
            ),
            scheduler_block_size=4,
            single_type_managers=[
                SimpleNamespace(
                    block_pool=SimpleNamespace(namespace_id=None), bundle_allocator=None
                ),
                SimpleNamespace(
                    block_pool=SimpleNamespace(namespace_id=None), bundle_allocator=None
                ),
            ],
            find_longest_cache_hit=lambda hashes, tokens: (([], []), 0),
        )
        self.block_pool = self.coordinator.block_pool
        self.rows = {}
        self.allocations = []
        self.cached = []
        self.freed = []
        self.pressure = False
        self.allocate_window_head = False
        self.invalidated = []
        self.restored = []
        for manager in self.coordinator.single_type_managers:
            manager.block_pool._maybe_evict_cached_block = self._invalidate

    def _invalidate(self, block):
        self.invalidated.append(block)
        block.reset_hash()

    def get_blocks(self, request_id):
        return KVCacheBlocks(self.rows.get(request_id, ([], [])))

    def get_block_ids(self, request_id):
        return self.get_blocks(request_id).get_block_ids()

    def allocate_slots(self, request, **kwargs):
        self.allocations.append((request, kwargs))
        assert kwargs["delay_cache_blocks"] is True
        assert kwargs["num_new_tokens"] == 0
        assert kwargs["num_external_computed_tokens"] == 8
        assert len(request.block_hashes) == 2
        if self.pressure:
            return None
        self.rows[request.request_id] = (
            [_block(101), _block(102)],
            [_block(104 if self.allocate_window_head else 0), _block(103)],
        )
        return self.get_blocks(request.request_id)

    def cache_blocks(self, request, tokens):
        assert request.request_id in self.rows
        assert tokens == 8
        self.cached.append(request)

    def free(self, request):
        self.freed.append(request.request_id)
        self.rows.pop(request.request_id, None)

    def restore_block_keys(self, request, group_ids):
        self.restored.append((request.request_id, tuple(group_ids)))
        return 1


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "314159")
    init_none_hash(sha256)
    clock = [100.0]
    monkeypatch.setattr(archive, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def build(role="producer", tp_size=2, allocator=None, **config):
        cfg = SimpleNamespace(
            enabled=True,
            archive_enabled=True,
            role=role,
            producer_apc=True,
            archive_max_blocks=64,
            archive_max_inflight=1,
            archive_timeout_s=3.0,
            apc_restore=False,
            apc_restore_max_inflight=4,
            apc_restore_timeout_s=10.0,
            store_export=False,
            store_generated="auto",
            store_export_share=False,
        )
        for name, value in config.items():
            setattr(cfg, name, value)
        monkeypatch.setattr(archive, "get_unified_kv_config", lambda: cfg)
        producer = _request("p-request", range(4))
        producer.num_computed_tokens = 4
        producer.status = RequestStatus.FINISHED_LENGTH_CAPPED
        consumer = _request("d-request", range(4), generation=5)
        consumer.append_output_token_ids(list(range(4, 9)))
        consumer.num_computed_tokens = 8
        consumer.status = RequestStatus.FINISHED_STOPPED
        handoff = UnifiedKVRequestHandoff(
            request_id=producer.request_id,
            warm_pages_by_layer={"full": [0], "window": [0]},
            logical_page_count_by_layer={"full": 1, "window": 1},
            storage_page_size_by_layer={"full": 4, "window": 4},
            remote_owner_by_layer={"full": "producer", "window": None},
            transfer_mode_by_layer={"full": "partial", "window": "window"},
            request_generation=3,
            handoff_epoch=7,
        )
        consumer_handoff = UnifiedKVRequestHandoff(
            request_id=consumer.request_id,
            warm_pages_by_layer=handoff.warm_pages_by_layer,
            logical_page_count_by_layer=handoff.logical_page_count_by_layer,
            storage_page_size_by_layer=handoff.storage_page_size_by_layer,
            remote_owner_by_layer=handoff.remote_owner_by_layer,
            transfer_mode_by_layer=handoff.transfer_mode_by_layer,
            request_generation=5,
            handoff_epoch=7,
        )
        consumer.kv_transfer_params = with_unified_kv_request_handoff(
            dict(
                do_remote_prefill=False,
                remote_engine_id="producer",
                remote_request_id=producer.request_id,
                request_generation=3,
                prefill_request_id=1,
                tp_size=tp_size,
                remote_num_tokens=4,
                apc_restore=True,
            ),
            consumer_handoff,
        )
        owner = SimpleNamespace(
            engine_id=role,
            kv_cache_config=_cache_config(),
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
                parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
                speculative_config=None,
            ),
            _prefill_request_ids={producer.request_id: 1},
            get_unified_kv_producer_handoff=lambda request_id: handoff,
        )
        manager = MockAllocator() if allocator is None else allocator
        if allocator is None:
            manager.rows[producer.request_id] = ([_block(10)], [_block(11)])
            manager.rows[consumer.request_id] = (
                [_block(0), _block(20)],
                [_block(0), _block(30)],
            )
        controller = archive.NixlArchiveScheduler(owner)
        requests = {producer.request_id: producer, consumer.request_id: consumer}
        controller.advance(manager, requests, reserved_blocks={None: 6})
        plan = ArchivePlan(
            archive_id="consumer:transaction",
            producer_request_id="p-request",
            consumer_request_id="d-request",
            prefill_request_id=1,
            request_generation=3,
            consumer_generation=5,
            handoff_epoch=7,
            producer_engine_id="producer",
            consumer_engine_id="consumer",
            tp_size=tp_size,
            tp_rank=0,
            num_tokens=8,
            num_prompt_tokens=4,
            token_ids=tuple(range(8)),
            block_hashes=tuple(consumer.block_hashes),
            hash_block_size=4,
            hash_fingerprint=controller._fingerprint,
            pages=(
                ArchivePage("full", 0, "producer", 10),
                ArchivePage("full", 1, "decode", 20),
                ArchivePage("window", 1, "decode", 30),
            ),
        )
        return SimpleNamespace(
            controller=controller,
            manager=manager,
            requests=requests,
            plan=plan,
            producer=producer,
            consumer=consumer,
            owner=owner,
            cfg=cfg,
            clock=clock,
            advance=lambda: controller.advance(manager, requests, {None: 6}),
        )

    return build


def _event(kind, plan, rank=0, payload=None):
    if payload is None:
        payload = (
            replace(plan, tp_rank=rank).to_wire()
            if kind in ("offer", "offered")
            else {
                "request_id": plan.producer_request_id,
                "success": kind == "done",
            }
        )
    return dict(kind=kind, archive_id=plan.archive_id, rank=rank, payload=payload)


def _send(state, kind, ranks=(0, 1), payload=None):
    state.controller.update_events(
        tuple(_event(kind, state.plan, rank, payload) for rank in ranks)
    )
    state.advance()


def _assert_rejected_without_transfer(state):
    commands = state.controller.take_commands()
    assert commands and all(command["kind"] == "ack" for command in commands)
    assert all(command["committed"] is False for command in commands)
    assert all(command["no_transfer"] is True for command in commands)
    return commands[0]


def test_producer_waits_across_steps_and_publishes_after_all_done(factory):
    state = factory()
    _send(state, "offer", (0,))
    assert state.controller.pending
    assert not state.manager.allocations
    _send(state, "offer", (0,))
    assert not state.manager.allocations
    _send(state, "offer", (1,))
    commands = state.controller.take_commands()
    assert [item["kind"] for item in commands] == ["prepare"]
    assert set(commands[0]["plans"]) == {0, 1}
    assert {(p["layer_name"], p["logical_page"]) for p in commands[0]["targets"]} == {
        ("full", 0),
        ("full", 1),
        ("window", 1),
    }
    synthetic, kwargs = state.manager.allocations[0]
    assert kwargs["reserved_blocks"] == {None: 6}
    assert synthetic.cache_salt == "conversation"
    assert synthetic.request_id not in state.requests
    assert not state.manager.cached
    _send(state, "done", (1,))
    _send(state, "done", (1,))
    assert not state.manager.cached
    assert not state.manager.freed
    _send(state, "done", (0,))
    assert state.manager.cached == [synthetic]
    assert state.manager.freed == [synthetic.request_id]
    assert state.controller.take_commands()[0]["committed"] is True
    assert not state.controller.pending
    _send(state, "offer", (0, 1))
    assert len(state.manager.allocations) == 1
    assert all(cmd["committed"] for cmd in state.controller.take_commands())
    _send(state, "done")
    assert state.manager.freed == [synthetic.request_id]


def test_timeout_keeps_prepared_targets_until_every_rank_drains(factory):
    state = factory()
    _send(state, "offer")
    synthetic = state.manager.allocations[0][0]
    # Even without take_commands(), prepare is already potentially in flight.
    state.clock[0] += 4
    state.advance()
    assert [cmd["kind"] for cmd in state.controller.take_commands()] == [
        "prepare",
        "cancel",
    ]
    assert not state.manager.freed
    _send(state, "done")
    assert not state.manager.cached
    assert not state.manager.freed
    _send(state, "drained", (0,))
    state.clock[0] += 100
    state.advance()
    assert state.controller.pending
    assert not state.manager.freed
    _send(state, "drained", (1,))
    assert state.manager.freed == [synthetic.request_id]
    assert state.controller.take_commands()[0]["committed"] is False
    assert state.producer.request_id in state.manager.rows


def test_inflight_quarantine_budget_rejects_another_transaction(factory):
    state = factory()
    _send(state, "offer")
    state.controller.take_commands()
    state.clock[0] += 4
    state.advance()
    state.controller.take_commands()
    other = replace(state.plan, archive_id="other", producer_request_id="other-request")
    state.controller.update_events((_event("offer", other),))
    state.advance()
    reply = state.controller.take_commands()[0]
    assert reply["committed"] is False
    assert reply["reason"] == "inflight_budget"
    assert len(state.manager.allocations) == 1
    assert not state.manager.freed


def test_missing_offer_rank_timeout_rejects_without_allocation(factory):
    state = factory()
    _send(state, "offer", (0,))
    state.clock[0] += 4
    state.advance()
    assert not state.manager.allocations
    assert not state.manager.freed
    _assert_rejected_without_transfer(state)
    _send(state, "offer", (1,))
    reply = state.controller.take_commands()[0]
    assert set(reply["plans"]) == {1}
    assert reply["committed"] is False
    assert not state.controller.pending


@pytest.mark.parametrize(
    "changes",
    [
        {"hash_fingerprint": "different"},
        {"num_prompt_tokens": 0},
        {"producer_engine_id": "wrong"},
        {"prefill_request_id": 9},
        {"request_generation": 99},
        {"handoff_epoch": 99},
        {"block_hashes": (b"bad", b"hash")},
        {"token_ids": tuple(range(1, 9))},
        {
            "pages": (
                ArchivePage("full", 0, "producer", 10),
                ArchivePage("full", 1, "decode", 20),
            )
        },
        {
            "pages": (
                ArchivePage("full", 0, "producer", 99),
                ArchivePage("full", 1, "decode", 20),
                ArchivePage("window", 1, "decode", 30),
            )
        },
        {
            "pages": (
                ArchivePage("full", 0, "producer", 10),
                ArchivePage("full", 1, "producer", 10),
                ArchivePage("window", 1, "decode", 30),
            )
        },
    ],
)
def test_producer_rejects_invalid_identity_hashes_and_source_pages(factory, changes):
    state = factory()
    state.plan = replace(state.plan, **changes)
    _send(state, "offer")
    assert not state.manager.allocations
    assert not state.manager.cached
    assert not state.manager.freed
    _assert_rejected_without_transfer(state)


def test_producer_checks_actual_held_pages_not_historical_logical_row(factory):
    state = factory()
    # A writeback moved page zero to another still-owned producer block.
    state.manager.rows[state.producer.request_id] = ([_block(12)], [_block(11)])
    state.plan = replace(
        state.plan,
        pages=(ArchivePage("full", 0, "producer", 12), *state.plan.pages[1:]),
    )
    _send(state, "offer")
    assert state.controller.take_commands()[0]["kind"] == "prepare"


def test_shared_producer_source_is_not_stable(factory):
    state = factory()
    state.manager.rows[state.producer.request_id][0][0].ref_cnt = 2
    _send(state, "offer")
    assert not state.manager.allocations
    assert state.controller.take_commands()[0]["reason"] == "producer_source_shared"


def test_copy_invalidates_all_native_sibling_hashes_without_free(factory):
    state = factory()
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    block = pool.get_new_blocks(1)[0]
    pool.touch([block])
    state.manager.rows[state.producer.request_id] = ([block], [block])
    for group_id, manager in enumerate(state.manager.coordinator.single_type_managers):
        manager.block_pool = pool
        pool.cache_full_blocks(
            state.producer,
            [block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=4,
            kv_cache_group_id=group_id,
        )
    block_hash = state.producer.block_hashes[0]
    assert pool.get_cached_block(block_hash, [0, 1]) == [block, block]
    state.plan = replace(
        state.plan,
        pages=(
            ArchivePage("full", 0, "producer", block.block_id),
            *state.plan.pages[1:],
        ),
    )
    free_before = pool.get_num_free_blocks()
    _send(state, "offer")
    assert state.controller.take_commands()[0]["kind"] == "prepare"
    assert block.ref_cnt == 2
    assert pool.get_num_free_blocks() == free_before
    assert pool.get_cached_block(block_hash, [0]) is None
    assert pool.get_cached_block(block_hash, [1]) is None
    assert not state.manager.freed


def test_producer_bundle_sibling_refs_are_not_external_sharing(factory):
    state = factory()
    shared = state.manager.rows[state.producer.request_id][0][0]
    shared.ref_cnt = 2
    state.manager.rows[state.producer.request_id][1][0] = shared
    _send(state, "offer")
    assert state.controller.take_commands()[0]["kind"] == "prepare"


def test_copy_invalidates_all_native_source_sibling_hashes_without_free(factory):
    from vllm.v1.core.block_pool import BlockPool

    state = factory()
    pool = BlockPool(64, enable_caching=True, hash_block_size=4)
    source = pool.get_new_blocks(1)[0]
    pool.touch([source])
    state.manager.rows["p-request"] = ([source], [source])
    for manager in state.manager.coordinator.single_type_managers:
        manager.block_pool = pool
    for group_id in (0, 1):
        pool.cache_full_blocks(state.producer, [source], 0, 1, 4, group_id)
    raw_hash = state.producer.block_hashes[0]
    assert pool.get_cached_block(raw_hash, [0, 1]) == [source, source]
    assert pool.cached_block_count == 1
    free_before = pool.get_num_free_blocks()
    state.plan = replace(
        state.plan,
        pages=(
            ArchivePage("full", 0, "producer", source.block_id),
            *state.plan.pages[1:],
        ),
    )
    _send(state, "offer")
    assert state.controller.take_commands()[0]["kind"] == "prepare"
    assert pool.get_cached_block(raw_hash, [0]) is None
    assert pool.get_cached_block(raw_hash, [1]) is None
    assert pool.cached_block_count == 0
    assert source.ref_cnt == 2
    assert pool.get_num_free_blocks() == free_before
    assert state.manager.rows["p-request"] == ([source], [source])
    assert not state.manager.freed


def test_rank_plan_conflict_rejects_before_allocation(factory):
    state = factory()
    _send(state, "offer", (0,))
    state.plan = replace(state.plan, consumer_generation=6)
    _send(state, "offer", (1,))
    assert not state.manager.allocations
    _assert_rejected_without_transfer(state)


def test_conflicting_done_cancels_and_waits_for_drained(factory):
    state = factory()
    _send(state, "offer")
    state.controller.take_commands()
    _send(state, "done", (0,), {"request_id": "p-request", "success": True, "bytes": 1})
    _send(state, "done", (0,), {"request_id": "p-request", "success": True, "bytes": 2})
    _send(state, "done", (1,))
    assert not state.manager.cached
    assert not state.manager.freed
    assert state.controller.take_commands()[0]["kind"] == "cancel"
    _send(state, "drained")
    assert len(state.manager.freed) == 1
    assert state.controller.take_commands()[0]["committed"] is False


@pytest.mark.parametrize("rank", [-1, 2, True, "0"])
def test_invalid_rank_cannot_complete_transaction(factory, rank):
    state = factory()
    _send(state, "offer")
    state.controller.take_commands()
    state.controller.update_events((_event("done", state.plan, rank),))
    state.advance()
    assert not state.manager.cached
    assert not state.manager.freed
    assert state.controller.take_commands()[0]["kind"] == "cancel"


@pytest.mark.parametrize(
    "payload",
    [
        {"request_id": "another-request", "success": True},
        {"request_id": "p-request", "success": False},
    ],
)
def test_done_with_wrong_identity_or_failure_is_not_completion(factory, payload):
    state = factory()
    _send(state, "offer")
    state.controller.take_commands()
    _send(state, "done", payload=payload)
    assert not state.manager.cached
    assert not state.manager.freed
    assert state.controller.take_commands()[0]["kind"] == "cancel"


def test_done_before_prepare_is_not_a_completion_proof(factory):
    state = factory()
    state.controller.update_events(
        (_event("offer", state.plan), _event("done", state.plan))
    )
    state.advance()
    assert not state.manager.allocations
    _assert_rejected_without_transfer(state)


@pytest.mark.parametrize(
    "pressure,extra_head,budget",
    [
        (True, False, 64),
        (False, True, 64),
        (False, False, 4),
    ],
)
def test_unpublished_allocation_failure_frees_only_synthetic(
    factory, pressure, extra_head, budget
):
    state = factory(archive_max_blocks=budget)
    state.manager.pressure = pressure
    state.manager.allocate_window_head = extra_head
    _send(state, "offer")
    assert len(state.manager.allocations) == 1
    _assert_rejected_without_transfer(state)
    assert state.manager.freed == [state.manager.allocations[0][0].request_id]
    assert not state.manager.cached
    assert state.producer.request_id in state.manager.rows


def test_physical_budget_distinguishes_namespaces_and_shared_blocks(factory):
    state = factory(role="consumer", archive_max_blocks=1)
    state.manager.rows[state.consumer.request_id] = (
        [_block(0), _block(20)],
        [_block(0), _block(20)],
    )
    state.manager.coordinator.single_type_managers[1].block_pool.namespace_id = 1
    assert not state.controller.request_finished(
        state.consumer, state.manager.get_block_ids(state.consumer.request_id)
    )
    state.manager.coordinator.single_type_managers[1].block_pool.namespace_id = None
    assert state.controller.request_finished(
        state.consumer, state.manager.get_block_ids(state.consumer.request_id)
    )
    assert len(next(iter(state.controller._transactions.values())).held) == 1


def test_decoder_freeze_schema_and_release_only_after_all_retired(factory):
    state = factory(role="consumer")
    assert state.controller.request_finished(
        state.consumer, state.manager.get_block_ids(state.consumer.request_id)
    )
    command = state.controller.take_commands()[0]
    assert command["kind"] == "freeze"
    spec = command["spec"]
    assert spec["token_ids"] == tuple(range(8))
    assert spec["computed_tokens"] == 8
    assert spec["consumer_generation"] == 5
    assert spec["request_generation"] == 3
    assert spec["producer_computed_tokens"] == 4
    assert spec["use_eagle"] is False
    assert not {"tp_rank", "num_tokens", "pages"} & spec.keys()
    state.plan = replace(state.plan, archive_id=command["archive_id"])
    _send(state, "offered")
    _send(state, "retired", (1,), {"request_id": "d-request", "committed": True})
    assert not state.controller.take_commands()
    assert not state.manager.freed
    _send(state, "retired", (0,), {"request_id": "d-request", "committed": True})
    assert state.controller.take_commands() == (
        {
            "kind": "release",
            "archive_id": state.plan.archive_id,
            "request_id": "d-request",
        },
    )
    assert not state.manager.freed
    assert not state.controller.pending


def test_decoder_failed_freeze_requires_cancel_and_all_retired(factory):
    state = factory(role="consumer")
    assert state.controller.request_finished(
        state.consumer, state.manager.get_block_ids(state.consumer.request_id)
    )
    freeze = state.controller.take_commands()[0]
    state.plan = replace(state.plan, archive_id=freeze["archive_id"])
    _send(
        state,
        "failed",
        (0,),
        {"request_id": "d-request", "reason": "mirror_invalid", "quarantined": False},
    )
    cancel = state.controller.take_commands()[0]
    assert cancel["kind"] == "cancel"
    assert cancel["plans"] == {}
    assert cancel["spec"] == freeze["spec"]
    state.clock[0] += 400
    state.advance()
    assert state.controller.pending
    assert not state.controller.take_commands()
    _send(state, "retired", (0,), {"request_id": "d-request", "committed": False})
    assert not state.controller.take_commands()
    _send(state, "retired", (1,), {"request_id": "d-request", "committed": False})
    assert state.controller.take_commands()[0]["kind"] == "release"
    assert not state.manager.freed


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("status", RequestStatus.FINISHED_ABORTED),
        ("num_computed_tokens", 7),
        ("block_hashes", []),
        ("lora_request", object()),
        ("mm_features", [object()]),
        ("num_output_placeholders", 1),
        ("resumable", True),
    ],
)
def test_decoder_refusal_never_delays_normal_free(factory, attribute, value):
    state = factory(role="consumer")
    setattr(state.consumer, attribute, value)
    assert not state.controller.request_finished(
        state.consumer, state.manager.get_block_ids(state.consumer.request_id)
    )
    assert not state.controller.pending


def test_fingerprint_requires_fixed_seed_and_matches_config(factory, monkeypatch):
    state = factory()
    assert (
        archive.archive_hash_fingerprint(state.owner.vllm_config)
        == state.controller._fingerprint
    )
    monkeypatch.setenv("PYTHONHASHSEED", "8")
    assert (
        archive.archive_hash_fingerprint(state.owner.vllm_config)
        != state.controller._fingerprint
    )
    for value in ("random", "", "4294967296"):
        monkeypatch.setenv("PYTHONHASHSEED", value)
        assert archive.archive_hash_fingerprint(state.owner.vllm_config) is None
    monkeypatch.delenv("PYTHONHASHSEED")
    assert archive.archive_hash_fingerprint(state.owner.vllm_config) is None


def test_disabled_controller_has_no_archive_work(factory):
    state = factory(role="consumer", archive_enabled=False)
    state.controller.update_events(
        (_event("offer", replace(state.plan, hash_fingerprint="unused")),)
    )
    assert not state.controller.request_finished(state.consumer, None)
    assert not state.controller.pending
    assert not state.manager.allocations


@pytest.mark.parametrize("apc,enable_caching", [(False, True), (True, False)])
def test_producer_requires_native_prefix_caching(factory, apc, enable_caching):
    state = factory(producer_apc=apc)
    state.manager.enable_caching = enable_caching
    _send(state, "offer")
    assert not state.manager.allocations
    _assert_rejected_without_transfer(state)


def test_complete_native_hit_deduplicates_without_any_new_allocation(factory):
    state = factory()
    cached_rows = ([_block(101), _block(102)], [_block(0), _block(103)])
    state.manager.coordinator.find_longest_cache_hit = lambda hashes, tokens: (
        cached_rows,
        8,
    )
    _send(state, "offer")
    assert not state.manager.allocations
    assert not state.manager.freed
    reply = state.controller.take_commands()[0]
    assert reply["committed"] is True
    assert reply["reason"] == "deduplicated"


def test_incompatible_bundle_hit_falls_back_to_full_fresh_allocation(factory):
    state = factory()
    bundle = object()
    for manager in state.manager.coordinator.single_type_managers:
        manager.bundle_allocator = bundle
    cached_rows = ([_block(101), _block(102)], [_block(0), _block(103)])
    state.manager.coordinator.find_longest_cache_hit = lambda hashes, tokens: (
        cached_rows,
        8,
    )
    _send(state, "offer")
    assert len(state.manager.allocations) == 1
    assert state.controller.take_commands()[0]["kind"] == "prepare"


def test_external_bundle_hit_with_per_layer_rows_deduplicates(factory):
    """Hits installed per layer may differ between siblings and still match."""
    state = factory()
    bundle = SimpleNamespace(external_hits=True)
    for manager in state.manager.coordinator.single_type_managers:
        manager.bundle_allocator = bundle
    cached_rows = ([_block(101), _block(102)], [_block(0), _block(103)])
    state.manager.coordinator.find_longest_cache_hit = lambda hashes, tokens: (
        cached_rows,
        8,
    )
    _send(state, "offer")
    assert not state.manager.allocations
    reply = state.controller.take_commands()[0]
    assert reply["committed"] is True
    assert reply["reason"] == "deduplicated"


def test_tombstones_stay_bounded_and_cannot_resurrect_live_request(factory):
    state = factory()
    _send(state, "offer")
    state.controller.take_commands()
    _send(state, "done")
    state.controller.take_commands()
    for index in range(140):
        state.controller._remember(f"other:{index}", False, state.plan)
    assert len(state.controller._tombstones) == 128
    assert state.plan.archive_id not in state.controller._tombstones
    _send(state, "offer", (0,))
    assert state.controller.take_commands()[0]["committed"] is False
    assert len(state.manager.allocations) == 1


def test_native_allocator_skips_window_heads_and_hashes_only_after_done(factory):
    state = factory()
    manager = KVCacheManager(
        state.owner.kv_cache_config,
        max_model_len=64,
        scheduler_block_size=4,
        hash_block_size=4,
        enable_caching=True,
    )
    state.producer.num_computed_tokens = 0
    manager.allocate_slots(state.producer, num_new_tokens=4, delay_cache_blocks=True)
    state.producer.num_computed_tokens = 4
    rows = manager.get_block_ids(state.producer.request_id)
    state.plan = replace(
        state.plan,
        pages=(ArchivePage("full", 0, "producer", rows[0][0]), *state.plan.pages[1:]),
    )
    state.manager = manager
    state.advance = lambda: state.controller.advance(manager, state.requests, 0)
    _send(state, "offer")
    command = state.controller.take_commands()[0]
    assert command["kind"] == "prepare"
    txn = next(iter(state.controller._transactions.values()))
    target_rows = manager.get_blocks(txn.synthetic.request_id).blocks
    assert target_rows[1][0].is_null
    assert all(block.block_hash is None for row in target_rows for block in row)
    _send(state, "done", (0,))
    assert (
        manager.coordinator.find_longest_cache_hit(list(state.plan.block_hashes), 8)[1]
        < 8
    )
    _send(state, "done", (1,))
    assert state.controller.take_commands()[0]["committed"] is True
    assert (
        manager.coordinator.find_longest_cache_hit(list(state.plan.block_hashes), 8)[1]
        == 8
    )


@pytest.fixture
def wired(factory, monkeypatch):
    p, d = factory(), factory(role="consumer")
    network = Network()
    copy_events = []

    def new_event():
        event = Event()
        copy_events.append(event)
        return event

    monkeypatch.setattr(torch.cuda, "Event", new_event)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *, device: Stream(device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kw: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(aw, "time", SimpleNamespace(monotonic=lambda: p.clock[0]))
    endpoints = {"producer": [], "consumer": []}
    for rank in range(2):
        workers = {}
        for role, stride, offsets in (
            ("producer", 24, (4, 16)),
            ("consumer", 20, (0, 12)),
        ):
            worker = make_worker(
                role,
                network,
                blocks=128,
                stride=stride,
                offsets=offsets,
                ordinals=(0, 1),
            )
            worker.tp_rank = rank
            worker.world_size = 2
            for old, new in (("a", "full"), ("b", "window")):
                region = worker.local_packed_layer_regions.pop(old)
                region.layer_name = new
                worker.local_packed_layer_regions[new] = region
                worker.device_kv_caches[new] = worker.device_kv_caches.pop(old)
            workers[role] = worker
        for role, remote in (("producer", "consumer"), ("consumer", "producer")):
            worker = workers[role]
            address = f"{remote}:{rank}"
            worker._remote_agents[remote] = {rank: address}
            worker.remote_packed_layer_regions[remote] = {
                rank: workers[remote].local_packed_layer_regions
            }
            worker.remote_packed_layer_xfer_handles[remote] = {rank: address}
            endpoint = aw.NixlArchiveWorker(worker)
            endpoints[role].append(endpoint)
            network.workers[f"{role}:{rank}"] = endpoint
        workers["producer"].device_kv_caches["full"][10, :4] = 71 + rank
        workers["consumer"].device_kv_caches["full"][20, :4] = 81 + rank
        workers["consumer"].device_kv_caches["window"][30, :4] = 91 + rank
    assert d.controller.request_finished(
        d.consumer, d.manager.get_block_ids(d.consumer.request_id)
    )
    freeze = d.controller.take_commands()[0]
    plan = replace(p.plan, archive_id=freeze["archive_id"])
    p.plan = d.plan = plan

    def collect():
        for state, role in ((p, "producer"), (d, "consumer")):
            state.controller.update_events(
                tuple(
                    event
                    for endpoint in endpoints[role]
                    for event in endpoint.take_events()
                )
            )
            state.advance()

    def start(state, role):
        commands = state.controller.take_commands()
        for endpoint in endpoints[role]:
            endpoint.start(commands)
        network.pump()
        return commands

    def offer(ranks=(0, 1)):
        for rank in ranks:
            endpoints["consumer"][rank].offer(replace(plan, tp_rank=rank))
        network.pump()
        collect()

    return SimpleNamespace(
        p=p,
        d=d,
        endpoints=endpoints,
        network=network,
        copy_events=copy_events,
        offer=offer,
        collect=collect,
        start=start,
    )


def test_wired_scheduler_worker_copy_commit_and_retirement(wired):
    wired.offer()
    assert wired.start(wired.p, "producer")[0]["kind"] == "prepare"
    assert not wired.p.manager.cached
    assert not wired.p.manager.freed
    for event in wired.copy_events:
        event.ready = True
    for endpoint in wired.endpoints["producer"]:
        endpoint.poll()
    wired.network.pump()
    for rank in (0, 1):
        endpoint = wired.endpoints["consumer"][rank]
        endpoint.worker.nixl_wrapper.complete()
        endpoint.poll()
        wired.network.pump()
        wired.collect()
        if rank == 0:
            assert not wired.p.manager.cached
            assert not wired.p.manager.freed
    assert len(wired.p.manager.cached) == 1
    assert wired.start(wired.p, "producer")[0]["committed"] is True
    wired.collect()
    assert wired.start(wired.d, "consumer")[0]["kind"] == "release"
    for rank, endpoint in enumerate(wired.endpoints["producer"]):
        for layer, block, value in (
            ("full", 101, 71),
            ("full", 102, 81),
            ("window", 103, 91),
        ):
            assert (
                endpoint.worker.device_kv_caches[layer][block, :4].tolist()
                == [value + rank] * 4
            )
    for endpoint in wired.endpoints["consumer"]:
        assert endpoint.take_finished() == {"d-request"}
        assert endpoint.take_finished() == set()
    assert not wired.p.controller.pending
    assert not wired.d.controller.pending


def test_wired_preprepare_rejection_uses_no_transfer_ack(wired):
    wired.p.cfg.producer_apc = False
    wired.offer()
    commands = wired.start(wired.p, "producer")
    assert [command["kind"] for command in commands] == ["ack"]
    assert commands[0]["committed"] is False
    assert commands[0]["no_transfer"] is True
    assert not wired.p.manager.allocations
    wired.collect()
    assert wired.start(wired.d, "consumer")[0]["kind"] == "release"
    for endpoint in wired.endpoints["consumer"]:
        assert endpoint.take_finished() == {"d-request"}
        assert not endpoint.worker.nixl_wrapper.transfers


def test_wired_inflight_timeout_cannot_free_until_last_rank_dma_retires(wired):
    wired.offer()
    wired.start(wired.p, "producer")
    for event in wired.copy_events:
        event.ready = True
    for endpoint in wired.endpoints["producer"]:
        endpoint.poll()
    wired.network.pump()
    wired.p.clock[0] += 4
    wired.p.advance()
    assert wired.start(wired.p, "producer")[0]["kind"] == "cancel"
    wired.collect()
    assert not wired.p.manager.freed
    assert not wired.p.manager.cached
    for rank in (0, 1):
        endpoint = wired.endpoints["consumer"][rank]
        endpoint.worker.nixl_wrapper.complete()
        endpoint.poll()
        wired.network.pump()
        wired.collect()
        if rank == 0:
            assert not wired.p.manager.freed
    assert len(wired.p.manager.freed) == 1
    assert not wired.p.manager.cached
    assert wired.start(wired.p, "producer")[0]["committed"] is False
    wired.collect()
    commands = wired.start(wired.d, "consumer")
    assert commands[-1]["kind"] == "release"
    assert all(item["kind"] in ("cancel", "release") for item in commands)


def test_wired_dedupe_has_explicit_no_transfer_retirement(wired):
    cached_rows = ([_block(101), _block(102)], [_block(0), _block(103)])
    wired.p.manager.coordinator.find_longest_cache_hit = lambda hashes, tokens: (
        cached_rows,
        8,
    )
    wired.offer()
    assert not wired.p.manager.allocations
    command = wired.start(wired.p, "producer")[0]
    assert command["kind"] == "ack" and command["committed"] is True
    assert command["no_transfer"] is True
    wired.collect()
    assert wired.start(wired.d, "consumer")[0]["kind"] == "release"
    for endpoint in wired.endpoints["consumer"]:
        assert endpoint.take_finished() == {"d-request"}
        assert not endpoint.worker.nixl_wrapper.transfers


def test_wired_missing_rank_timeout_rejects_late_offer_via_worker_tombstone(wired):
    wired.offer((0,))
    wired.p.clock[0] += 4
    wired.p.advance()
    command = wired.start(wired.p, "producer")[0]
    assert command["kind"] == "ack" and command["committed"] is False
    assert command["no_transfer"] is True
    wired.collect()
    commands = wired.start(wired.d, "consumer")
    assert all(item["kind"] == "cancel" for item in commands)
    wired.offer((1,))
    command = wired.start(wired.p, "producer")[0]
    assert command["no_transfer"] is True and command["committed"] is False
    wired.collect()
    commands = wired.start(wired.d, "consumer")
    assert commands[-1]["kind"] == "release"
    assert all(item["kind"] in ("cancel", "release") for item in commands)
    assert not wired.p.manager.allocations
    for endpoint in wired.endpoints["consumer"]:
        assert endpoint.take_finished() == {"d-request"}


def _worker_roundtrip(factory):
    from tests.v1.unified_kv.test_archive_worker import Network, Transport
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.archive_worker import (
        NixlArchiveWorker,
    )

    producer, decoder = factory(), factory(role="consumer")
    network = Network()
    workers = {"producer": [], "consumer": []}
    for engine, remote in (("producer", "consumer"), ("consumer", "producer")):
        for rank in range(2):
            transport = Transport(network)
            worker = SimpleNamespace(
                engine_id=engine,
                tp_rank=rank,
                world_size=2,
                _remote_agents={remote: {rank: f"{remote}:{rank}"}},
                nixl_wrapper=transport,
                _archive_frozen_requests={},
                _archive_mirrors={},
                _archive_pending_offers={},
                _archive_cancelled_pending={},
                _archive_local_retired={},
                _archive_local_finished=set(),
                _refresh_unified_kv_lease_exempt=Mock(),
                _ready_requests=Queue(),
                _send_heartbeats=Mock(),
                _step_peer_fetch=Mock(),
            )
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
                NixlPullConnectorWorker,
            )

            worker._retire_unoffered_archive = MethodType(
                NixlPullConnectorWorker._retire_unoffered_archive, worker
            )
            transport.worker = worker
            endpoint = NixlArchiveWorker(worker)
            worker._archive = endpoint
            workers[engine].append(endpoint)
            network.workers[f"{engine}:{rank}"] = endpoint
    assert decoder.controller.request_finished(
        decoder.consumer, decoder.manager.get_block_ids("d-request")
    )
    freeze = decoder.controller.take_commands()[0]
    plan = replace(producer.plan, archive_id=freeze["archive_id"])
    producer.plan = decoder.plan = plan
    return SimpleNamespace(
        p=producer, d=decoder, net=network, workers=workers, freeze=freeze, plan=plan
    )


def _offer_real_workers(pair):
    for rank, worker in enumerate(pair.workers["consumer"]):
        worker.offer(replace(pair.plan, tp_rank=rank))
        pair.d.controller.update_events(worker.take_events())
    pair.d.advance()
    pair.net.pump()
    for worker in pair.workers["producer"]:
        pair.p.controller.update_events(worker.take_events())
    pair.p.advance()


def _execute_worker_commands(pair, role):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    state = pair.p if role == "producer" else pair.d
    commands = state.controller.take_commands()
    for worker in pair.workers[role]:
        if role == "consumer":
            metadata = NixlConnectorMetadata()
            metadata.unified_kv_archive_commands = commands
            NixlPullConnectorWorker.start_load_kv(worker.worker, metadata)
        else:
            worker.start(commands)
    pair.net.pump()
    return commands


def _finish_real_workers(pair, committed):
    from tests.v1.unified_kv.test_archive_worker import message

    for rank, worker in enumerate(pair.workers["consumer"]):
        worker.handle_notification(
            message(aw.UKV_ARCHIVE_ACCEPT, replace(pair.plan, tp_rank=rank), targets=())
        )
        assert not worker.worker.nixl_wrapper.transfers
        events = worker.take_events()
        retired = [event for event in events if event["kind"] == "retired"]
        assert len(retired) == len(events) == 1
        assert retired[0]["payload"]["committed"] is committed
        pair.d.controller.update_events(events)
        pair.d.advance()
        assert not worker.take_finished()
        if rank == 0:
            assert not pair.d.controller.take_commands()
            assert not pair.d.manager.freed
    commands = _execute_worker_commands(pair, "consumer")
    assert [command["kind"] for command in commands] == ["release"]
    for endpoint in pair.workers["consumer"]:
        finished = endpoint.take_finished() | endpoint.worker._archive_local_finished
        assert finished == {"d-request"}
        endpoint.worker._archive_local_finished.clear()
    # The normal scheduler frees only after the worker finished-sending quorum.
    pair.d.manager.free(pair.d.consumer)
    assert pair.d.manager.freed == ["d-request"]
    assert not pair.d.controller.pending
    assert not pair.p.manager.freed
    assert all(
        not worker.worker.nixl_wrapper.transfers
        for group in pair.workers.values()
        for worker in group
    )


def test_real_workers_unprepared_rejection_retires_without_write(factory):
    pair = _worker_roundtrip(factory)
    pair.p.cfg.producer_apc = False
    _offer_real_workers(pair)
    commands = _execute_worker_commands(pair, "producer")
    assert [command["kind"] for command in commands] == ["ack"]
    assert commands[0]["committed"] is False
    _finish_real_workers(pair, False)
    assert not pair.p.manager.allocations


def test_real_workers_native_dedupe_retires_without_write(factory):
    pair = _worker_roundtrip(factory)
    manager = KVCacheManager(
        pair.p.owner.kv_cache_config,
        max_model_len=64,
        scheduler_block_size=4,
        hash_block_size=4,
        enable_caching=True,
    )
    pair.p.producer.num_computed_tokens = 0
    manager.allocate_slots(pair.p.producer, num_new_tokens=4, delay_cache_blocks=True)
    pair.p.producer.num_computed_tokens = 4
    rows = manager.get_block_ids(pair.p.producer.request_id)
    pair.plan = replace(
        pair.plan,
        pages=(ArchivePage("full", 0, "producer", rows[0][0]), *pair.plan.pages[1:]),
    )
    pair.p.plan = pair.d.plan = pair.plan
    cached = _request("existing-native-cache", range(8))
    manager.allocate_slots(
        cached,
        num_new_tokens=0,
        num_external_computed_tokens=8,
        delay_cache_blocks=True,
    )
    manager.cache_blocks(cached, 8)
    manager.free(cached)
    assert manager.coordinator.find_longest_cache_hit(cached.block_hashes, 8)[1] == 8
    pair.p.controller.advance(manager, pair.p.requests, 0)
    pair.p.advance = lambda: pair.p.controller.advance(manager, pair.p.requests, 0)
    _offer_real_workers(pair)
    commands = _execute_worker_commands(pair, "producer")
    assert [command["kind"] for command in commands] == ["ack"]
    assert commands[0]["committed"] is True
    assert commands[0]["reason"] == "deduplicated"
    _finish_real_workers(pair, True)


def test_real_workers_failed_freeze_cancels_without_offer(factory, monkeypatch):
    from queue import SimpleQueue
    from types import MethodType

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )
    from vllm.v1.unified_kv import staging_provider

    pair = _worker_roundtrip(factory)
    monkeypatch.setattr(staging_provider, "drain_archive_remaps", lambda **kwargs: None)
    metadata = NixlConnectorMetadata()
    metadata.unified_kv_archive_commands = (pair.freeze,)
    for endpoint in pair.workers["consumer"]:
        worker = endpoint.worker
        worker._archive_local_retired = {}
        worker._archive_local_finished = set()
        worker._ready_requests = SimpleQueue()
        worker._refresh_unified_kv_lease_exempt = lambda metadata: None
        worker._send_heartbeats = lambda metadata: None
        worker._step_peer_fetch = lambda metadata: None
        worker._retire_unoffered_archive = MethodType(
            NixlPullConnectorWorker._retire_unoffered_archive, worker
        )
        NixlPullConnectorWorker.prepare_unified_kv_archives(
            worker, metadata, lambda request_id: None
        )
        events = endpoint.take_events()
        assert [event["kind"] for event in events] == ["failed"]
        assert not endpoint._transfers
        pair.d.controller.update_events(events)
    pair.d.advance()
    commands = pair.d.controller.take_commands()
    assert [command["kind"] for command in commands] == ["cancel"]
    assert commands[0]["request_id"] == "d-request"
    assert commands[0]["plans"] == {}
    metadata.unified_kv_archive_commands = commands
    for rank, endpoint in enumerate(pair.workers["consumer"]):
        NixlPullConnectorWorker.start_load_kv(endpoint.worker, metadata)
        events = endpoint.take_events()
        assert [event["kind"] for event in events] == ["retired"]
        pair.d.controller.update_events(events)
        pair.d.advance()
        assert not endpoint.worker._archive_local_finished
        if rank == 0:
            assert not pair.d.controller.take_commands()
        assert not pair.d.manager.freed
    commands = pair.d.controller.take_commands()
    assert [command["kind"] for command in commands] == ["release"]
    metadata.unified_kv_archive_commands = commands
    for endpoint in pair.workers["consumer"]:
        NixlPullConnectorWorker.start_load_kv(endpoint.worker, metadata)
        assert endpoint.worker._archive_local_finished == {"d-request"}
        assert not endpoint.worker._archive_frozen_requests
    pair.d.manager.free(pair.d.consumer)
    assert pair.d.manager.freed == ["d-request"]
    assert not pair.d.controller.pending
    assert not pair.net.sent


def _restore_plan(state, pages, rank=0):
    return replace(
        state.plan,
        kind="restore",
        tp_rank=rank,
        num_tokens=4,
        token_ids=(),
        block_hashes=(),
        hash_block_size=1,
        hash_fingerprint="restore",
        pages=pages,
    )


def _offer_restore(state, pages_by_rank):
    state.controller.update_events(
        tuple(
            dict(
                kind="offer",
                archive_id=state.plan.archive_id,
                rank=rank,
                payload=_restore_plan(state, pages, rank).to_wire(),
            )
            for rank, pages in pages_by_rank.items()
        )
    )
    state.advance()
    return state.controller.take_commands()


def test_producer_restore_targets_homes_per_rank_and_rekeys_after_all_done(factory):
    state = factory(apc_restore=True, archive_enabled=False)
    [prepare] = _offer_restore(
        state, {0: (ArchivePage("full", 0, "decode", 20),), 1: ()}
    )
    assert prepare["kind"] == "prepare"
    # Workers target their own pages; only the home rows are sent.
    assert "targets" not in prepare
    assert prepare["homes"] == {"full": (10,)}
    assert prepare["held"] == {"full": (10,)}
    # Restoring writes home blocks in place: nothing is allocated or evicted.
    assert not state.manager.allocations and not state.manager.invalidated
    _send(state, "done", ranks=(0,))
    assert not state.manager.restored
    assert not state.controller.take_finalized()
    _send(state, "done", ranks=(1,))
    assert state.manager.restored == [("p-request", (0,))]
    [ack] = state.controller.take_commands()
    assert (ack["kind"], ack["committed"], ack["no_transfer"]) == ("ack", True, False)
    assert not state.controller.pending
    # The committed prompt is now stable and keyed: offered for export once.
    [finalized] = state.controller.take_finalized()
    original = state.controller._requests["p-request"]
    assert finalized.request is original
    assert finalized.num_tokens == original.num_prompt_tokens
    assert finalized.kv_cache_manager is state.manager
    assert not state.controller.take_finalized()


@pytest.mark.parametrize(
    "config,reason",
    [
        ({"producer_apc": False}, "restore_disabled"),
        ({"apc_restore": False}, "restore_disabled"),
    ],
)
def test_producer_restore_rejects_when_it_cannot_rekey(factory, config, reason):
    state = factory(**{"apc_restore": True, "archive_enabled": False, **config})
    state.controller._restore_enabled = state.controller.cfg.apc_restore
    state.controller._enabled = True
    commands = _offer_restore(state, {0: (), 1: ()})
    assert [(c["kind"], c["committed"], c["no_transfer"]) for c in commands] == [
        ("ack", False, True)
    ]
    assert reason in commands[0]["reason"]
    assert not state.manager.restored
    assert not state.controller.take_finalized()


def test_consumer_restores_when_archive_is_disabled(factory):
    state = factory(role="consumer", apc_restore=True, archive_enabled=False)
    held = state.manager.get_block_ids("d-request")
    assert state.controller.request_finished(state.consumer, held)
    [freeze] = state.controller.take_commands()
    spec = freeze["spec"]
    assert freeze["kind"] == "freeze"
    assert (spec["kind"], spec["restore_layers"]) == ("restore", {"full": 4})
    assert (spec["num_tokens"], spec["token_ids"], spec["block_hashes"]) == (4, (), ())
    state.plan = replace(_restore_plan(state, ()), archive_id=freeze["archive_id"])
    _send(state, "offered", ranks=(0, 1))
    assert not state.controller.take_commands()
    _send(state, "retired", payload={"request_id": "d-request", "committed": True})
    assert [c["kind"] for c in state.controller.take_commands()] == ["release"]
    assert not state.controller.pending


def test_restore_outlives_the_archive_timeout_until_its_own(factory):
    state = factory(role="consumer", apc_restore=True, archive_enabled=False)
    assert state.controller.request_finished(
        state.consumer, state.manager.get_block_ids("d-request")
    )
    [freeze] = state.controller.take_commands()
    state.clock[0] += state.cfg.archive_timeout_s + 1
    state.advance()
    assert not state.controller.take_commands()
    state.clock[0] += state.cfg.apc_restore_timeout_s
    state.advance()
    [cancel] = state.controller.take_commands()
    assert (cancel["kind"], cancel["reason"]) == ("cancel", "timeout")
    assert cancel["archive_id"] == freeze["archive_id"]


def test_consumer_skips_restore_quietly_when_the_producer_does_not_serve_it(
    factory, monkeypatch
):
    state = factory(role="consumer", apc_restore=True, archive_enabled=False)
    del state.consumer.kv_transfer_params["apc_restore"]
    logged = []
    monkeypatch.setattr(state.controller, "_log", lambda *args: logged.append(args))
    held = state.manager.get_block_ids("d-request")
    assert not state.controller.request_finished(state.consumer, held)
    assert not state.controller.take_commands()
    assert not logged


@pytest.mark.parametrize(
    "params,chat_end,num_tokens",
    [
        # Thinking mode: the export stops at the prompt the producer already
        # stored at its handoff, so there is nothing to restore.
        (dict(ukv_export=True, ukv_prompt_exported=True), (0, 1), None),
        (dict(ukv_prompt_exported=True), (2, 3), None),
        # Chat mode: only the restore carries the generated tokens to the store.
        (dict(ukv_export=True, ukv_prompt_exported=True), (2, 3), 8),
        # Without a handoff export the restore is the prompt's way there.
        (dict(ukv_export=True), (0, 1), 4),
    ],
)
def test_consumer_skips_a_restore_the_handoff_export_covers(
    factory, monkeypatch, params, chat_end, num_tokens
):
    state = factory(
        role="consumer", apc_restore=True, archive_enabled=False, store_export=True
    )
    # The prompt is tokens 0..3; a chat-mode prompt would end (Assistant, </think>).
    state.controller._chat_prompt_end = chat_end
    state.consumer.kv_transfer_params.update(params)
    logged = []
    monkeypatch.setattr(state.controller, "_log", lambda *args: logged.append(args))
    held = state.manager.get_block_ids("d-request")
    restored = state.controller.request_finished(state.consumer, held)
    commands = state.controller.take_commands()
    if num_tokens is None:
        assert not restored and not commands
        assert logged == [(None, "skipped", "prompt_exported", "d-request")]
    else:
        [freeze] = commands
        assert restored and freeze["kind"] == "freeze"
        assert freeze["spec"]["num_tokens"] == num_tokens


def test_consumer_restore_rejects_a_plan_that_carries_pages(factory):
    state = factory(role="consumer", apc_restore=True, archive_enabled=False)
    assert state.controller.request_finished(
        state.consumer, state.manager.get_block_ids("d-request")
    )
    [freeze] = state.controller.take_commands()
    state.plan = replace(
        _restore_plan(state, (ArchivePage("full", 0, "decode", 20),)),
        archive_id=freeze["archive_id"],
    )
    _send(state, "offered", ranks=(0,))
    [cancel] = state.controller.take_commands()
    assert (cancel["kind"], cancel["reason"]) == ("cancel", "frozen_identity_mismatch")


def test_consumer_restore_offers_the_pages_it_holds():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    worker = SimpleNamespace(
        tp_rank=0,
        _archive_peer_restore={"p": {0: True}},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["full"])]
        ),
    )
    spec = dict(
        kind="restore",
        archive_id="restore",
        producer_request_id="p-request",
        consumer_request_id="d-request",
        prefill_request_id=7,
        request_generation=1,
        consumer_generation=1,
        handoff_epoch=3,
        producer_engine_id="p",
        consumer_engine_id="d",
        tp_size=1,
        num_prompt_tokens=10,
        num_tokens=10,
        token_ids=(),
        block_hashes=(),
        hash_block_size=1,
        hash_fingerprint="restore",
        restore_layers={"full": 4},
        scheduler_blocks=((20, 21, 22),),
    )
    plan = NixlPullConnectorWorker._plan_unified_kv_restore
    # Page 1 is not held locally; page 2 is the partial tail, never restored.
    assert plan(worker, spec, ((20, 0, 22),)).pages == (
        ArchivePage("full", 0, "decode", 20),
    )
    with pytest.raises(ValueError, match="decode_source_not_held"):
        plan(worker, spec, ((20, 77, 22),))
    worker._archive_peer_restore = {}
    with pytest.raises(ValueError, match="does not support restore"):
        plan(worker, spec, ((20, 21, 22),))


def _export_spec(state, **params):
    state.consumer.kv_transfer_params.update(ukv_export=True, **params)
    held = state.manager.get_block_ids("d-request")
    assert state.controller.request_finished(state.consumer, held)
    [freeze] = state.controller.take_commands()
    return freeze["spec"]


@pytest.mark.parametrize("computed,in_flight", [(8, 0), (9, 1)])
def test_consumer_restore_carries_the_generated_boundary_for_an_export(
    factory, computed, in_flight
):
    state = factory(
        role="consumer", apc_restore=True, archive_enabled=False, store_export=True
    )
    # Async scheduling finishes a request with its next step already scheduled.
    state.consumer.num_computed_tokens = computed
    state.consumer.num_output_placeholders = in_flight
    spec = _export_spec(state, ukv_store_generated=True)
    assert spec["export"] is True
    assert spec["scheduler_block_size"] == 4
    assert [g["group_id"] for g in spec["groups"]] == [0, 1]
    assert (spec["num_prompt_tokens"], spec["num_tokens"]) == (4, 8)
    # Only the tokens past the prompt; the producer hashes them.
    assert spec["token_ids"] == tuple(range(4, 8))
    assert spec["block_hashes"] == ()
    assert spec["group_layers"] == ()


@pytest.mark.parametrize(
    "mode,params,chat_end,tail",
    [
        ("auto", dict(ukv_store_generated=False), (2, 3), False),
        ("auto", {}, (2, 3), True),
        ("auto", {}, (0, 1), False),
        ("0", dict(ukv_store_generated=True), (2, 3), False),
        ("1", dict(ukv_store_generated=False), (), True),
    ],
)
def test_generated_tokens_follow_flag_then_template_then_switch(
    factory, mode, params, chat_end, tail
):
    state = factory(
        role="consumer",
        apc_restore=True,
        archive_enabled=False,
        store_export=True,
        store_generated=mode,
    )
    # The prompt is tokens 0..3; a chat-mode prompt would end (Assistant, </think>).
    state.controller._chat_prompt_end = chat_end
    spec = _export_spec(state, **params)
    assert spec["export"] is True
    assert spec["num_tokens"] == (8 if tail else 4)


def test_consumer_restore_exports_only_for_a_producer_that_asks(factory):
    state = factory(
        role="consumer", apc_restore=True, archive_enabled=False, store_export=True
    )
    held = state.manager.get_block_ids("d-request")
    assert state.controller.request_finished(state.consumer, held)
    [freeze] = state.controller.take_commands()
    assert "export" not in freeze["spec"]


def test_consumer_offers_what_an_export_needs_beyond_the_restore():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    spec = dict(
        num_prompt_tokens=9,
        num_tokens=16,
        restore_layers={"full": 4},
        groups=(
            dict(
                group_id=0,
                layer_names=("full", "indexer"),
                block_size=4,
                sliding_window=None,
            ),
            dict(group_id=1, layer_names=("window",), block_size=4, sliding_window=5),
        ),
        group_layers=(),
    )
    rows = ((20, 21, 22, 23, 24), (0, 0, 0, 31, 32))
    held = [{20, 21, 22, 23}, {31}]
    pages = NixlPullConnectorWorker._export_offer(spec, rows, held)
    assert {(p.layer_name, p.logical_page, p.block_id) for p in pages} == {
        # Prompt pages of the layer the restore does not cover.
        ("indexer", 0, 20),
        ("indexer", 1, 21),
        # Pages past the prompt up to the boundary (24 is not held any more).
        ("full", 2, 22),
        ("full", 3, 23),
        ("indexer", 2, 22),
        ("indexer", 3, 23),
        # The window tail ending at the boundary.
        ("window", 3, 31),
    }

    # A group the restore does not touch lists its pages once.
    spec.update(restore_layers={}, group_layers=(("full", "indexer"),))
    pages = NixlPullConnectorWorker._export_offer(spec, rows, held)
    assert {p.layer_name for p in pages if p.layer_name != "window"} == {"full"}


def test_consumer_restore_lists_an_untouched_layer_group_once(factory, monkeypatch):
    state = factory(
        role="consumer", apc_restore=True, archive_enabled=False, store_export=True
    )
    full, window = state.controller._groups()
    grouped = replace(window, layer_names=("window", "window.b"))
    monkeypatch.setattr(state.controller, "_groups", lambda: (full, grouped))
    spec = _export_spec(state, ukv_store_generated=True)
    # The restore covers "full" only.
    assert spec["group_layers"] == (("window", "window.b"),)
