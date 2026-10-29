# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MooncakeStoreConnector: per-layer page addressing and finalized exports."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import (
    scheduler,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    ChunkedTokenDatabase,
    KeyMetadata,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

from .test_mooncake_store_worker import (
    _install_fake_mooncake,
    _make_load_req,
    _make_store_recving_thread,
    _make_store_sending_thread,
    _make_vllm_config,
    _patch_worker_runtime,
    _write_mooncake_config,
)
from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS = 10
FRAME = 256


def test_prepare_value_addresses_each_layer_page_of_the_group():
    db = ChunkedTokenDatabase(KeyMetadata("m", 0, 0, 0, 0), block_size=16)
    db.set_kv_caches_base_addr([0x1000])
    db.set_block_len([FRAME])
    db.set_layer_slices([(0x1000 + 32, FRAME, 64), (0x1000 + 160, FRAME, 16)])
    addrs, sizes, block_id = db.prepare_value(16, 32, [7, 3, 9])
    assert block_id == 3
    assert addrs == [0x1000 + 32 + 3 * FRAME, 0x1000 + 160 + 3 * FRAME]
    assert sizes == [64, 16]


def _kv_cache_config(groups: list[list[str]]) -> KVCacheConfig:
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=None)
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layers, spec) for layers in groups],
    )


def _worker(tmp_path, monkeypatch, groups):
    store = MagicMock()
    store.setup.return_value = 0
    store.register_buffer.return_value = 0
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {"protocol": "tcp", "master_server_address": "127.0.0.1:50051"},
        ),
    )
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.hash_block_size = None
    return worker.MooncakeStoreWorker(vllm_config, _kv_cache_config(groups))


def _packed_views(layers: dict[str, tuple[int, int]]) -> dict[str, torch.Tensor]:
    """Blocks-first views of one storage; layer -> (offset, page bytes)."""
    storage = torch.zeros(NUM_BLOCKS * FRAME, dtype=torch.uint8)
    return {
        name: storage.as_strided((NUM_BLOCKS, size), (FRAME, 1), offset)
        for name, (offset, size) in layers.items()
    }


def test_register_kv_caches_keys_only_each_groups_layer_pages(tmp_path, monkeypatch):
    # Group 0 owns two adjacent slots (merged); group 1 one slot further on.
    w = _worker(tmp_path, monkeypatch, [["a", "b"], ["c"]])
    caches = _packed_views({"a": (0, 96), "b": (96, 32), "c": (192, 48)})
    base = caches["a"].untyped_storage().data_ptr()
    w.register_kv_caches(caches)
    assert w.token_dbs[0].layer_slices == [(base, FRAME, 128)]
    assert w.token_dbs[1].layer_slices == [(base + 192, FRAME, 48)]
    addrs, sizes, _ = w.token_dbs[1].prepare_value(0, 16, [4])
    assert (addrs, sizes) == ([base + 192 + 4 * FRAME], [48])


def test_register_kv_caches_keeps_frames_for_kv_first_layouts(tmp_path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, [["a"]])
    w.register_kv_caches({"a": torch.zeros(2, NUM_BLOCKS, 16, dtype=torch.uint8)})
    assert w.token_dbs[0].layer_slices is None


def test_lookup_of_a_fresh_prompt_probes_only_chunk_zero(tmp_path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, [["a"]])
    w.store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    hashes = [bytes([i + 1]) * 4 for i in range(8)]
    assert w.lookup(128, hashes) == 0
    [call] = w.store.batch_is_exist.call_args_list
    assert call.args[0] == [w.token_dbs[0].key_for(hashes[0])]
    # A stored prefix still gets the full lookup.
    w.store.batch_is_exist.side_effect = lambda keys: [1] * len(keys)
    assert w.lookup(128, hashes) == 128


def test_worker_metadata_counts_finished_exports_per_worker():
    merged = MooncakeStoreWorkerMetadata({"e1": 1}).aggregate(
        MooncakeStoreWorkerMetadata({"e1": 1, "e2": 1})
    )
    assert merged.finished_exports == {"e1": 2, "e2": 1}


class _Lease:
    def __init__(self, block_ids):
        self.block_ids = block_ids
        self.relocated_pages = 1
        self.num_pinned_blocks = 3
        self.released = 0

    def release(self):
        self.released += 1


class _Prefix:
    def __init__(self, num_tokens, error=None):
        self.request_id = "p-request"
        self.num_tokens = num_tokens
        self.num_prompt_tokens = num_tokens
        self.block_hashes = [f"h{i}".encode() for i in range(num_tokens // 16)]
        self.error = error
        self.masks = None
        self.lease = None

    def pin(self, num_tokens, masks):
        if self.error:
            raise ValueError(self.error)
        self.masks = masks
        self.lease = _Lease(tuple([1] * (num_tokens // 16) for _ in masks))
        return self.lease


def _export_scheduler(save_on_finalize=True):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector", kv_role="kv_producer"
    )
    vllm_config.kv_transfer_config.kv_connector_extra_config["save_on_finalize"] = (
        save_on_finalize
    )
    full = FullAttentionSpec(block_size=64, num_kv_heads=1, head_size=8, dtype=None)
    window = SlidingWindowSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=None, sliding_window=16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["window"], window),
        ],
    )
    with patch.object(scheduler, "LookupKeyClient"):
        sched = scheduler.MooncakeStoreScheduler(vllm_config, kv_cache_config)
    sched._num_workers = 2
    return sched


def test_save_on_finalize_exports_once_and_releases_after_every_worker():
    sched = _export_scheduler()
    prefix = _Prefix(num_tokens=72)
    sched.on_unified_kv_finalized(prefix)
    # Aligned down to the store granularity (the 64-token full block); the
    # window group needs only the page before that boundary.
    assert prefix.masks[0] is None
    assert prefix.masks[1] == [False, False, False, True]
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert (meta.is_export, meta.can_save, meta.load_spec) == (True, True, None)
    assert meta.token_len_chunk == 64
    assert meta.block_ids == prefix.lease.block_ids
    assert meta.page_masks == prefix.masks
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests

    sched.update_connector_worker_meta(MooncakeStoreWorkerMetadata({meta.req_id: 1}))
    assert prefix.lease.released == 0
    assert sched.has_pending_exports()
    sched.update_connector_worker_meta(MooncakeStoreWorkerMetadata({meta.req_id: 1}))
    assert prefix.lease.released == 1
    assert not sched.has_pending_exports()
    sched.update_connector_worker_meta(MooncakeStoreWorkerMetadata({meta.req_id: 1}))
    assert prefix.lease.released == 1


def test_export_saves_exactly_the_pinned_chunks():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *_: [1] * len(keys)
    thread = _make_store_sending_thread(store)
    hashes = [bytes([i + 1]) * 4 for i in range(3)]
    thread.add_stored_request("ukv-export:x")
    thread._handle_request(
        scheduler.ReqMeta(
            req_id="ukv-export:x",
            token_len_chunk=48,
            # Chunk 0 was not pinned; its block id is a placeholder.
            block_ids=([0, 5, 6],),
            block_hashes=hashes,
            can_save=True,
            is_export=True,
            page_masks=([False, True, True],),
        )
    )
    keys, addrs = store.batch_put_from_multi_buffers.call_args.args[:2]
    assert [key.rsplit("@", 1)[-1] for key in keys] == [h.hex() for h in hashes[1:]]
    assert addrs == [[0x1000 + 5 * 256], [0x1000 + 6 * 256]]


def test_puts_are_split_into_capped_sub_batches():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *_: [1] * len(keys)
    thread = _make_store_sending_thread(store)
    thread.max_keys_per_batch = 2
    hashes = [bytes([i + 1]) * 4 for i in range(5)]
    thread.add_stored_request("r")
    thread._handle_request(
        scheduler.ReqMeta(
            req_id="r",
            token_len_chunk=80,
            block_ids=(list(range(5)),),
            block_hashes=hashes,
            can_save=True,
        )
    )
    calls = store.batch_put_from_multi_buffers.call_args_list
    assert [len(call.args[0]) for call in calls] == [2, 2, 1]
    assert thread._saved_offset["r"] == 80


def test_failed_get_sub_batch_reports_every_unloaded_block():
    store = MagicMock()
    results = iter([[1, 1], [1, -800]])
    store.batch_get_into_multi_buffers.side_effect = lambda *_: next(results)
    thread = _make_store_recving_thread(store)
    thread.max_keys_per_batch = 2
    hashes = [bytes([i + 1]) * 4 for i in range(5)]
    thread._handle_request(_make_load_req("r", hashes, token_len=80))
    assert store.batch_get_into_multi_buffers.call_count == 2
    # The failed key, plus the sub-batch never attempted.
    assert thread.get_and_clear_block_ids_with_load_errors() == {3, 4}


def test_save_on_finalize_skips_a_prefix_it_cannot_pin():
    sched = _export_scheduler()
    sched.on_unified_kv_finalized(_Prefix(num_tokens=64, error="unpinnable_page"))
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert not sched._exports


def test_save_on_finalize_never_delays_request_free():
    sched = _export_scheduler()
    assert sched.request_finished(SimpleNamespace(request_id="r"), ([1], [2])) == (
        False,
        None,
    )


def test_exports_ignored_without_save_on_finalize():
    sched = _export_scheduler(save_on_finalize=False)
    prefix = _Prefix(num_tokens=64)
    sched.on_unified_kv_finalized(prefix)
    assert prefix.lease is None
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests


def test_worker_reports_exports_in_metadata_not_finished_sending(tmp_path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, [["a"]])
    w.kv_send_thread = _make_store_sending_thread(MagicMock())
    meta = MooncakeStoreConnectorMetadata(set(), set())
    export = _Prefix(num_tokens=16)
    meta.add_request(
        scheduler.ReqMeta(
            req_id="ukv-export:x",
            token_len_chunk=16,
            block_ids=([1],),
            block_hashes=export.block_hashes,
            can_save=True,
            is_export=True,
        )
    )
    with patch.object(worker.torch.cuda, "Event"):
        sending, _ = w.get_finished(set(), meta)
    assert not sending and w.build_connector_worker_meta() is None
    # The send thread finished (even a failed put releases the blocks).
    w.kv_send_thread.dec_stored_request("ukv-export:x")
    empty = MooncakeStoreConnectorMetadata(set(), set())
    sending, _ = w.get_finished({"ukv-export:x"}, empty)
    assert not sending
    assert w.build_connector_worker_meta().finished_exports == {"ukv-export:x": 1}
    assert w.build_connector_worker_meta() is None
    assert "ukv-export:x" not in w.kv_send_thread.stored_requests
