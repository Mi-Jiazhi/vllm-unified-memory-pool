# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store lookup prefetch: a request's store lookup is submitted on arrival and
its result kept until admission, so the scheduler neither waits for a lookup
nor skips a step to issue one, and a failed admission does not look it up
again."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import (
    scheduler,
    worker,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.config import (
    get_unified_kv_config,
    reset_unified_kv_config_cache,
)

from .utils import create_request, create_scheduler, create_vllm_config

_SOCKET = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker"
_CLIENT = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler"


@pytest.fixture(autouse=True)
def _fresh_unified_kv_config():
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


class _Replies:
    """Socket ``recv``: each lookup waits for ``gate`` and returns ``value``."""

    def __init__(self, value: int, released: bool = True):
        self.value = value
        self.calls = 0
        self.gate = threading.Event()
        if released:
            self.gate.set()

    def __call__(self) -> bytes:
        self.calls += 1
        self.gate.wait(timeout=10)
        return self.value.to_bytes(4, "big")


def _client(replies: _Replies, refresh_s: float = 10.0) -> worker.LookupKeyClient:
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector", kv_role="kv_both"
    )
    with patch(f"{_SOCKET}.make_zmq_socket") as make_socket:
        client = worker.LookupKeyClient(vllm_config, refresh_s=refresh_s)
    make_socket.return_value.recv.side_effect = replies
    return client


def _wait(future, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not future.done():
        assert time.monotonic() < deadline, "lookup did not finish"
        time.sleep(0.002)


def test_prefetched_result_is_read_without_waiting_and_kept_for_retries():
    replies = _Replies(7)
    client = _client(replies)
    client.prefetch("r", 128, [])
    _wait(client.kept["r"].future)

    assert client.lookup("r", 128, [], non_block=True, keep=True) == 7
    # A failed admission reads it again without another lookup.
    assert client.lookup("r", 128, [], non_block=True, keep=True) == 7
    assert replies.calls == 1


def test_kept_lookup_in_flight_defers_when_async_and_waits_when_sync():
    replies = _Replies(7, released=False)
    client = _client(replies)
    client.prefetch("r", 128, [])

    assert client.lookup("r", 128, [], non_block=True, keep=True) is None
    threading.Timer(0.05, replies.gate.set).start()
    assert client.lookup("r", 128, [], non_block=False, keep=True) == 7
    assert replies.calls == 1


def test_stale_kept_result_is_served_while_it_refreshes():
    replies = _Replies(7)
    client = _client(replies, refresh_s=0.0)
    client.prefetch("r", 128, [])
    _wait(client.kept["r"].future)
    replies.gate.clear()
    replies.value = 9

    # Past refresh_s: served, and a refresh is submitted.
    assert client.lookup("r", 128, [], non_block=True, keep=True) == 7
    # The refresh is in flight: the old result, not a deferral.
    assert client.lookup("r", 128, [], non_block=True, keep=True) == 7
    replies.gate.set()
    _wait(client.kept["r"].future)
    assert client.lookup("r", 128, [], non_block=True, keep=True) == 9


def test_discard_drops_a_kept_result():
    replies = _Replies(7)
    client = _client(replies)
    client.prefetch("r", 128, [])
    _wait(client.kept["r"].future)

    client.discard("r")
    assert "r" not in client.kept
    replies.gate.clear()
    assert client.lookup("r", 128, [], non_block=True, keep=True) is None
    replies.gate.set()
    _wait(client.kept["r"].future)
    assert replies.calls == 2


def test_kept_lookup_resubmits_for_another_length():
    replies = _Replies(7)
    client = _client(replies)
    client.prefetch("r", 128, [])
    _wait(client.kept["r"].future)

    replies.value = 11
    assert client.lookup("r", 192, [], non_block=False, keep=True) == 11
    assert replies.calls == 2


def test_failed_kept_lookup_reports_no_hit_and_retries():
    client = _client(_Replies(7))
    client.prefetch("r", 128, [])
    entry = client.kept["r"]
    _wait(entry.future)
    entry.future = MagicMock(done=MagicMock(return_value=True))
    entry.future.result.side_effect = RuntimeError("socket closed")

    assert client.lookup("r", 128, [], non_block=True, keep=True) == 0
    assert "r" not in client.kept


def _store_kv_cache_config() -> KVCacheConfig:
    spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[KVCacheTensor(size=8192, shared_by=["layer0"])],
        kv_cache_groups=[KVCacheGroupSpec(["layer0"], spec)],
    )


def _store_scheduler(extra: dict) -> tuple[scheduler.MooncakeStoreScheduler, MagicMock]:
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )
    with (
        set_current_vllm_config(vllm_config),
        patch(f"{_CLIENT}.LookupKeyClient") as client_cls,
    ):
        sched = scheduler.MooncakeStoreScheduler(vllm_config, _store_kv_cache_config())
    return sched, client_cls.return_value


def _request(req_id: str, num_tokens: int) -> MagicMock:
    request = MagicMock()
    request.request_id = req_id
    request.num_tokens = num_tokens
    request.block_hashes = []
    return request


def test_store_scheduler_prefetches_on_arrival_and_discards_on_admission():
    sched, client = _store_scheduler({"lookup_async": True, "lookup_prefetch": True})
    block = sched._block_size
    request = _request("r1", 4 * block + 3)

    sched.on_new_request(request)
    client.prefetch.assert_called_once_with("r1", 4 * block, [])
    sched.on_new_request(_request("short", block - 1))
    assert client.prefetch.call_count == 1

    client.lookup.return_value = 3 * block
    assert sched.get_num_new_matched_tokens(request, 0) == (3 * block, True)
    assert client.lookup.call_args.kwargs == {"non_block": True, "keep": True}
    client.discard.assert_not_called()

    sched.update_state_after_alloc(request, MagicMock(), 3 * block)
    client.discard.assert_called_once_with("r1")


def test_store_scheduler_without_prefetch_looks_up_as_before():
    sched, client = _store_scheduler({})
    request = _request("r1", 4 * sched._block_size)

    sched.on_new_request(request)
    client.prefetch.assert_not_called()
    client.lookup.return_value = 0
    sched.get_num_new_matched_tokens(request, 0)
    assert client.lookup.call_args.kwargs == {"non_block": False, "keep": False}
    sched.update_state_after_alloc(request, MagicMock(), 0)
    client.discard.assert_not_called()


def test_store_lookup_switches_default_from_unified_kv_env(monkeypatch):
    env = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    assert get_unified_kv_config(env).store_lookup_refresh_s == 10.0
    monkeypatch.setenv("UNIFIED_KV_STORE_LOOKUP_ASYNC", "1")
    monkeypatch.setenv("UNIFIED_KV_STORE_LOOKUP_PREFETCH", "1")
    sched, _ = _store_scheduler({})
    assert sched.lookup_async and sched.lookup_prefetch
    # kv_connector_extra_config wins over the environment.
    sched, _ = _store_scheduler({"lookup_prefetch": False})
    assert not sched.lookup_prefetch


@pytest.mark.parametrize("prefetch", [False, True])
def test_prefetched_load_is_admitted_on_the_first_schedule(prefetch):
    block, prompt = 16, 160
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        block_size=block,
        max_num_batched_tokens=64,
        kv_connector_extra_config={"lookup_async": True, "lookup_prefetch": prefetch},
    )
    replies = _Replies(prompt - block, released=prefetch)
    with patch(f"{_SOCKET}.make_zmq_socket") as make_socket:
        make_socket.return_value.recv.side_effect = replies
        sched = create_scheduler(vllm_config)
    client = sched.connector.connector_scheduler.client
    request = create_request(num_tokens=prompt, block_size=block, do_remote_decode=True)

    sched.add_request(request)
    if prefetch:
        _wait(client.kept[request.request_id].future)
    sched.schedule()
    if not prefetch:
        # Without prefetch, the step that first sees it only issues the lookup.
        assert request.status == RequestStatus.WAITING
        replies.gate.set()
        _wait(client.futures[request.request_id])
        sched.schedule()

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert replies.calls == 1
    assert request.request_id not in client.kept
