# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint tails pinned in the step that computes them (step writes)."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request
from vllm.v1.unified_kv.config import UnifiedKVConfig

pytestmark = pytest.mark.cpu_test

HASH_BLOCK = 4
FULL, WINDOW, STATE = 0, 1, 2
INTERVAL = 4096
CHUNK = 2048


@pytest.fixture(autouse=True, scope="module")
def _hash_seed():
    init_none_hash(sha256)


def _manager(monkeypatch, *, step_write=True, role="producer", num_blocks=4096):
    config = UnifiedKVConfig(
        enabled=True,
        conserve_pool=True,
        peer_fetch_enabled=True,
        csa_storage_page_size=16,
        page_placement="worker",
        role=role,
        producer_apc=True,
        store_export=True,
        apc_restore=True,
        store_checkpoint_step_write=step_write,
    )
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: config
    )
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    full = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.float32
    )
    # A window tail needs 2 blocks; the state group mimics the compressor
    # state's 4-token blocks.
    window = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
        sliding_window=32,
    )
    state = SlidingWindowSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
        sliding_window=8,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["window"], window),
            KVCacheGroupSpec(["state"], state),
        ],
    )
    return KVCacheManager(
        kv_cache_config,
        max_model_len=1 << 16,
        scheduler_block_size=64,
        hash_block_size=HASH_BLOCK,
        enable_caching=True,
    )


def _request(request_id, num_tokens, offset=0):
    return Request(
        request_id=request_id,
        prompt_token_ids=[offset + i for i in range(num_tokens)],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )


def _step(manager, request, num_tokens):
    """Schedule and 'compute' one prefill chunk."""
    if request.num_computed_tokens == 0:
        hits, hit_tokens = manager.get_computed_blocks(request)
        request.num_computed_tokens = 0
        assert manager.allocate_slots(request, num_tokens, hit_tokens, hits)
        request.num_computed_tokens = hit_tokens
    else:
        assert manager.allocate_slots(request, num_tokens)
    request.num_computed_tokens += num_tokens


def _prefill(manager, request, upto):
    while request.num_computed_tokens < upto:
        _step(manager, request, min(CHUNK, upto - request.num_computed_tokens))


def _tail_pages(segment, block_size, need=2):
    return set(range(segment // block_size - need, segment // block_size))


def test_step_pins_select_only_window_and_state_tails(monkeypatch):
    manager = _manager(monkeypatch)
    request = _request("A", 3 * INTERVAL + 100)
    _step(manager, request, CHUNK)
    assert manager.take_checkpoint_tails() == []
    # One chunk that crosses two checkpoints yields one tail for each.
    _step(manager, request, 2 * INTERVAL)
    tails = manager.take_checkpoint_tails()
    assert [tail.segment for tail in tails] == [INTERVAL, 2 * INTERVAL]
    rows = manager.coordinator.get_blocks("A")
    for tail in tails:
        block_ids = tail.lease.block_ids
        assert block_ids[FULL] == {}
        assert set(block_ids[WINDOW]) == _tail_pages(tail.segment, 16)
        assert set(block_ids[STATE]) == _tail_pages(tail.segment, 4)
        for group in (WINDOW, STATE):
            for page, block_id in block_ids[group].items():
                assert rows[group][page].block_id == block_id
        assert tail.lease.num_pinned_blocks == 4 and tail.missing_pages == 0
    # Taken once; the replay boundary is not a checkpoint.
    _prefill(manager, request, request.num_prompt_tokens)
    [last] = manager.take_checkpoint_tails()
    assert last.segment == 3 * INTERVAL
    for tail in [*tails, last]:
        tail.lease.release()
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == 4095


def test_checkpoint_tail_pinned_before_skipped_free(monkeypatch):
    manager = _manager(monkeypatch, num_blocks=2048)
    pool = manager.block_pool
    request = _request("A", 3 * INTERVAL)
    _prefill(manager, request, INTERVAL + CHUNK)
    [tail] = manager.take_checkpoint_tails()
    pinned = [block for _, block in tail.lease.pins]
    # The window slid past the checkpoint: the request no longer holds it.
    _prefill(manager, request, 2 * INTERVAL + CHUNK)
    rows = manager.coordinator.get_blocks("A")
    for group in (WINDOW, STATE):
        assert all(rows[group][page].is_null for page in tail.lease.block_ids[group])
    assert all(block.ref_cnt == 1 for block in pinned)
    other_tails = manager.take_checkpoint_tails()
    # Every free block gets reallocated; the pinned ones are not among them.
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    assert not {id(block) for block in taken} & {id(block) for block in pinned}
    for group in (WINDOW, STATE):
        hashes = manager.coordinator.single_type_managers[group]
        block_size = hashes.block_size
        for page, block_id in tail.lease.block_ids[group].items():
            index = (page + 1) * block_size // HASH_BLOCK - 1
            key = make_block_hash_with_group_id(request.block_hashes[index], group)
            assert pool.cached_block_hash_to_block.contain(key, block_id)
    pool.free_blocks(taken)
    tail.lease.release()
    assert all(block.ref_cnt == 0 for block in pinned)
    for other in other_tails:
        other.lease.release()
    manager.free(request)
    assert pool.get_num_free_blocks() == 2047


def test_abort_releases_untransferred_checkpoint_pins(monkeypatch):
    manager = _manager(monkeypatch)
    pool = manager.block_pool
    baseline = pool.get_num_free_blocks()
    request = _request("A", 2 * INTERVAL + 100)
    _prefill(manager, request, INTERVAL + CHUNK)
    # Freed (preempted or aborted) before the step's tails were taken.
    manager.free(request)
    assert manager.take_checkpoint_tails() == []
    assert pool.get_num_free_blocks() == baseline
    # A resumed request pins the checkpoints its prefix hit does not cover.
    request.num_computed_tokens = 0
    _prefill(manager, request, request.num_prompt_tokens)
    [tail] = manager.take_checkpoint_tails()
    assert tail.segment == 2 * INTERVAL
    manager.free(request)
    assert pool.get_num_free_blocks() == baseline - tail.lease.num_pinned_blocks
    tail.lease.release()
    assert pool.get_num_free_blocks() == baseline


def test_checkpoints_inside_a_prefix_hit_are_not_pinned(monkeypatch):
    manager = _manager(monkeypatch)
    first = _request("A", 2 * INTERVAL + 100)
    _prefill(manager, first, first.num_prompt_tokens)
    for tail in manager.take_checkpoint_tails():
        tail.lease.release()
    manager.free(first)
    second = _request("B", 3 * INTERVAL + 100)
    hits, hit_tokens = manager.get_computed_blocks(second)
    assert hit_tokens > 2 * INTERVAL
    assert manager.allocate_slots(second, CHUNK, hit_tokens, hits)
    assert manager.take_checkpoint_tails() == []
    second.num_computed_tokens = hit_tokens + CHUNK
    _prefill(manager, second, second.num_prompt_tokens)
    assert [tail.segment for tail in manager.take_checkpoint_tails()] == [3 * INTERVAL]


@pytest.mark.parametrize("step_write,role", [(False, "producer"), (True, "consumer")])
def test_checkpoint_pins_off(monkeypatch, step_write, role):
    manager = _manager(monkeypatch, step_write=step_write, role=role)
    assert not manager.checkpoint_step_write_enabled
    request = _request("A", 2 * INTERVAL)
    _prefill(manager, request, request.num_prompt_tokens)
    assert manager.take_checkpoint_tails() == []


def test_scheduler_releases_tails_no_connector_takes(monkeypatch):
    manager = _manager(monkeypatch)
    pool = manager.block_pool
    request = _request("A", 2 * INTERVAL)
    _prefill(manager, request, INTERVAL + CHUNK)
    taken = []

    def offer(tail):
        taken.append(tail)
        return len(taken) > 1

    sched = SimpleNamespace(
        kv_cache_manager=manager,
        connector=SimpleNamespace(on_unified_kv_checkpoint_tail=offer),
    )
    Scheduler._offer_unified_kv_checkpoint_tails(sched)  # type: ignore[arg-type]
    [declined] = taken
    assert declined.lease.pins == []
    _prefill(manager, request, request.num_prompt_tokens)
    Scheduler._offer_unified_kv_checkpoint_tails(sched)  # type: ignore[arg-type]
    accepted = taken[1]
    assert accepted.lease.num_pinned_blocks == 4
    manager.free(request)
    accepted.lease.release()
    assert pool.get_num_free_blocks() == 4095


def _hit_tokens(manager, request):
    _, hit_tokens = manager.coordinator.find_longest_cache_hit(
        request.block_hashes, request.num_prompt_tokens - 1
    )
    return hit_tokens


def test_checkpoint_pinned_tails_still_serve_local_hits(monkeypatch):
    manager = _manager(monkeypatch)
    pool = manager.block_pool
    # Producer APC under pool conservation hits only blocks no writer holds.
    pool.require_free_cache_hits = True
    first = _request("A", 3 * INTERVAL + 100)
    _prefill(manager, first, first.num_prompt_tokens)
    tails = manager.take_checkpoint_tails()
    assert [tail.segment for tail in tails] == [INTERVAL, 2 * INTERVAL, 3 * INTERVAL]
    manager.free(first)
    # The store copies are still in flight: only the pins hold the tails.
    # A prompt forking from A past the second checkpoint hits there.
    fork = 2 * INTERVAL + 500
    second = Request(
        request_id="B",
        prompt_token_ids=list(range(fork)) + [1 << 20] * 4000,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )
    assert _hit_tokens(manager, second) == 2 * INTERVAL
    # Counting the pins as holders loses every checkpoint below the fork.
    pool.reader_pins = None
    assert _hit_tokens(manager, second) == 0
    pool.reader_pins = manager.coordinator._checkpoint_pins
    # Any other holder (here a touch, like another export's pin) still keeps
    # a tail from hits.
    block = tails[1].lease.pins[0][1]
    pool.touch([block])
    assert _hit_tokens(manager, second) == INTERVAL
    pool.free_blocks([block])
    for tail in tails:
        tail.lease.release()
    assert not manager.coordinator._checkpoint_pins
    assert _hit_tokens(manager, second) == 2 * INTERVAL
    assert pool.get_num_free_blocks() == 4095


def test_reader_pins_off_without_step_writes(monkeypatch):
    manager = _manager(monkeypatch, step_write=False)
    assert manager.block_pool.reader_pins is None


def test_hit_probe_names_what_holds_the_blocks(monkeypatch):
    manager = _manager(monkeypatch)
    pool = manager.block_pool
    coordinator = manager.coordinator
    first = _request("A", 3 * INTERVAL + 100)
    _prefill(manager, first, first.num_prompt_tokens)
    tails = manager.take_checkpoint_tails()
    manager.free(first)
    second = Request(
        request_id="B",
        prompt_token_ids=list(range(2 * INTERVAL + 500)) + [1 << 20] * 4000,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )
    assert coordinator.probe_cache_hit(second, 0) is None
    pool.require_free_cache_hits = True
    pool.reader_pins = None
    # The second checkpoint's window (2 blocks) and state (2 blocks) tails.
    assert coordinator.probe_cache_hit(second, 0) == (
        2 * INTERVAL,
        Counter(checkpoint=4),
    )
    block = tails[1].lease.pins[0][1]
    pool.touch([block])
    assert coordinator.probe_cache_hit(second, 0)[1] == Counter(checkpoint=3, request=1)
    pool.free_blocks([block])
    for tail in tails:
        tail.lease.release()
    assert coordinator.probe_cache_hit(second, 0) == (2 * INTERVAL, Counter())
