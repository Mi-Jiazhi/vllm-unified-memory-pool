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
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache
from vllm.v1.unified_kv.export_gate import (
    GateState,
    get_handoff_export_gate,
    reset_handoff_export_gate,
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
_C4A_SPEC = MLAAttentionSpec(
    block_size=64,
    num_kv_heads=1,
    head_size=512,
    dtype=torch.uint8,
    compress_ratio=4,
    model_version="deepseek_v4",
)


@pytest.fixture(autouse=True)
def _fresh_unified_kv_config():
    # Tests set UNIFIED_KV_* through monkeypatch; the parsed config is cached.
    reset_unified_kv_config_cache()
    reset_handoff_export_gate()
    yield
    reset_unified_kv_config_cache()
    reset_handoff_export_gate()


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
    def __init__(self, num_tokens, error=None, dead=(), block_sizes=None):
        self.request_id = "p-request"
        self.num_tokens = num_tokens
        self.num_prompt_tokens = num_tokens
        self.block_hashes = [f"h{i}".encode() for i in range(num_tokens // 16)]
        self.error = error
        # (group, page) pairs that no stable keyed block can serve.
        self.dead = set(dead)
        self.block_sizes = block_sizes
        self.masks = None
        self.lease = None

    def pin(self, num_tokens, masks, allow_missing=False):
        if self.error:
            raise ValueError(self.error)
        self.masks = masks
        ids = []
        for group, mask in enumerate(masks):
            bsize = self.block_sizes[group] if self.block_sizes else 16
            row = []
            for page in range(num_tokens // bsize):
                selected = mask is None or mask[page]
                if not selected:
                    row.append(0)
                elif (group, page) in self.dead:
                    if not allow_missing:
                        raise ValueError(f"unpinnable_page:group={group}")
                    row.append(0)
                else:
                    row.append(1)
            ids.append(row)
        self.lease = _Lease(tuple(ids))
        return self.lease


def _export_scheduler(save_on_finalize=True, c4a=False):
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
    groups = [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["window"], window)]
    if c4a:
        # A partial-residency C4A group: cold pages stay with the request.
        groups.insert(1, KVCacheGroupSpec(["c4a"], _C4A_SPEC))
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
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


def test_save_on_finalize_exports_checkpoint_tails_with_retention(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    monkeypatch.setenv("UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS", "-1")
    sched = _export_scheduler()
    # window group: block_size 16, sliding_window 16 -> need 1 block per hit,
    # lcm (store) block size 64. 256 blocks per 4096-token segment; a tail at
    # each segment boundary plus the replay boundary at the prompt end.
    prefix = _Prefix(num_tokens=3 * 4096)
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    window_mask = meta.page_masks[1]
    # Checkpoint tails at every 4096-token boundary plus the replay boundary
    # one store block (64 tokens) before the prompt end.
    assert sum(window_mask) == 4
    for boundary in (4096, 8192, 12288):
        assert window_mask[boundary // 16 - 1]
    assert window_mask[(12288 - 64) // 16 - 1]


def test_export_keeps_only_the_trailing_checkpoint_tails_by_default(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler()
    prefix = _Prefix(num_tokens=3 * 4096)
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    window_mask = meta.page_masks[1]
    # Default tail segments = 2: the 4096-token checkpoint is trimmed; the
    # 8192 and 12288 checkpoints and the replay boundary remain.
    assert sum(window_mask) == 3
    assert not window_mask[4096 // 16 - 1]
    assert window_mask[8192 // 16 - 1]
    assert window_mask[12288 // 16 - 1]
    assert window_mask[(12288 - 64) // 16 - 1]


def test_export_drops_an_unpinnable_checkpoint_tail_and_proceeds(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    monkeypatch.setenv("UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS", "-1")
    sched = _export_scheduler()
    # The 4096-token checkpoint tail (window group page 255) is gone; the
    # export keeps the other tails instead of failing the whole prefix.
    prefix = _Prefix(num_tokens=3 * 4096, dead={(1, 4096 // 16 - 1)})
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    window_mask = meta.page_masks[1]
    assert sum(window_mask) == 3
    assert not window_mask[4096 // 16 - 1]
    assert window_mask[8192 // 16 - 1]
    assert window_mask[12288 // 16 - 1]


def test_export_still_fails_when_a_replay_tail_is_unpinnable(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler()
    replay_page = (3 * 4096 - 64) // 16 - 1
    prefix = _Prefix(num_tokens=3 * 4096, dead={(1, replay_page)})
    sched.on_unified_kv_finalized(prefix)
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert not sched._exports
    assert prefix.lease.released == 1


def test_save_on_finalize_replay_boundary_only_without_retention(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "0")
    sched = _export_scheduler()
    prefix = _Prefix(num_tokens=3 * 4096)
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert sum(meta.page_masks[1]) == 2  # only the prompt-end replay boundary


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


# ---- exports at the producer handoff -------------------------------------- #

PROMPT = 3 * 4096 + 40
BOUNDARY = 3 * 4096


def _finish_on_every_worker(sched, export_id, failed=()):
    for _ in range(sched._num_workers):
        sched.update_connector_worker_meta(
            MooncakeStoreWorkerMetadata({export_id: 1}, tuple(failed))
        )


def test_handoff_export_selects_full_prompt(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler(c4a=True)
    prefix = _Prefix(num_tokens=PROMPT)
    assert sched.on_unified_kv_handoff(prefix)
    # Full and partial (C4A: warm and cold) groups pin every page strictly;
    # the window group its replay tail plus the trailing checkpoint tails.
    assert prefix.masks[0] is None and prefix.masks[1] is None
    window = prefix.masks[2]
    assert [page for page, keep in enumerate(window) if keep] == [
        8192 // 16 - 1,
        BOUNDARY // 16 - 1,
    ]
    [meta] = sched.pop_pending_handoff_exports()
    assert sched.pop_pending_handoff_exports() is None
    assert (meta.is_export, meta.can_save, meta.handoff_of) == (
        True,
        True,
        "p-request",
    )
    assert meta.token_len_chunk == BOUNDARY
    assert meta.page_masks == (None, None, window)
    assert sched._handoff_exports["p-request"][0] == BOUNDARY
    assert sched._exports[meta.req_id].phase == "handoff"
    # Submitted eagerly, so the step metadata does not carry it again.
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests


def test_handoff_export_falls_back_to_step_metadata():
    sched = _export_scheduler()
    assert sched.on_unified_kv_handoff(_Prefix(num_tokens=128))
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert meta.handoff_of == "p-request"
    assert sched.pop_pending_handoff_exports() is None


def test_handoff_export_strict_miss_skips_and_reports_every_group(
    monkeypatch, caplog_vllm
):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler(c4a=True)
    replay_page = BOUNDARY // 16 - 1
    # Group 0 sorts first and used to be the only one reported.
    dead = {(0, 3), (1, 5), (1, 6), (2, replay_page)}
    prefix = _Prefix(num_tokens=PROMPT, dead=dead)
    assert not sched.on_unified_kv_handoff(prefix)
    assert prefix.lease.released == 1
    assert sched.pop_pending_handoff_exports() is None
    assert not sched._exports and not sched._handoff_exports
    assert (
        f"request=p-request tokens={BOUNDARY} reason=unpinnable_page:group=0 "
        "phase=handoff missing_by_group=0:1,1:2,2:1"
    ) in caplog_vllm.text


def test_handoff_export_drops_missing_checkpoint_tails(monkeypatch, caplog_vllm):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler()
    checkpoint = 8192 // 16 - 1
    prefix = _Prefix(num_tokens=PROMPT, dead={(1, checkpoint)})
    assert sched.on_unified_kv_handoff(prefix)
    [meta] = sched.pop_pending_handoff_exports()
    assert not meta.page_masks[1][checkpoint]
    assert meta.page_masks[1][BOUNDARY // 16 - 1]
    assert "dropped_tails=1 phase=handoff" in caplog_vllm.text


def test_finalize_skips_prompt_covered_at_handoff(caplog_vllm):
    sched = _export_scheduler()
    prefix = _Prefix(num_tokens=PROMPT)
    assert sched.on_unified_kv_handoff(prefix)
    [meta] = sched.pop_pending_handoff_exports()
    _finish_on_every_worker(sched, meta.req_id)
    assert prefix.lease.released == 1
    assert f"tokens={BOUNDARY} seconds=" in caplog_vllm.text
    assert caplog_vllm.text.rstrip().endswith("phase=handoff")

    finalized = _Prefix(num_tokens=PROMPT)
    sched.on_unified_kv_finalized(finalized)
    assert finalized.lease is None
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert "reason=covered_at_handoff phase=finalize" in caplog_vllm.text
    assert "p-request" not in sched._handoff_exports

    # A synthetic (generated) prefix of the same request is exported as before.
    generated = _Prefix(num_tokens=PROMPT + 64)
    generated.request_id = "ukv-export:archive-1"
    sched.on_unified_kv_finalized(generated)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert meta.handoff_of is None


@pytest.mark.parametrize("handoff", ["off", "skipped"])
def test_finalize_without_handoff_export_falls_back_to_full_export(
    handoff, caplog_vllm
):
    sched = _export_scheduler()
    if handoff == "skipped":
        assert not sched.on_unified_kv_handoff(
            _Prefix(num_tokens=PROMPT, error="request_released")
        )
    prefix = _Prefix(num_tokens=PROMPT)
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert (meta.token_len_chunk, meta.handoff_of) == (BOUNDARY, None)
    assert sched._exports[meta.req_id].phase == "full"
    assert "dropped_tails=0 phase=full" in caplog_vllm.text


def test_incomplete_handoff_export_lets_the_finalize_export_again(caplog_vllm):
    sched = _export_scheduler()
    assert sched.on_unified_kv_handoff(_Prefix(num_tokens=PROMPT))
    [meta] = sched.pop_pending_handoff_exports()
    _finish_on_every_worker(sched, meta.req_id, failed=(meta.req_id,))
    assert "Mooncake export incomplete" in caplog_vllm.text
    prefix = _Prefix(num_tokens=PROMPT)
    sched.on_unified_kv_finalized(prefix)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert meta.handoff_of is None


def test_failed_exports_merge_across_workers():
    merged = MooncakeStoreWorkerMetadata({"e1": 1}, ("e1",)).aggregate(
        MooncakeStoreWorkerMetadata({"e1": 1, "e2": 1}, ("e1", "e2"))
    )
    assert merged.finished_exports == {"e1": 2, "e2": 1}
    assert merged.failed_exports == ("e1", "e2")


def _handoff_req(req_id="ukv-export:h", handoff_of="req", hashes=None):
    hashes = hashes or [bytes([i + 1]) * 4 for i in range(3)]
    return scheduler.ReqMeta(
        req_id=req_id,
        token_len_chunk=16 * len(hashes),
        block_ids=(list(range(1, len(hashes) + 1)),),
        block_hashes=hashes,
        can_save=True,
        is_export=True,
        page_masks=(None,),
        handoff_of=handoff_of,
    )


class _ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_handoff_export_reads_only_while_it_holds_the_binding(monkeypatch):
    monkeypatch.setattr(worker, "_INJECT_HANDOFF_PUT_DELAY_S", 0.01)
    gate = get_handoff_export_gate()
    gate.hold(7, "req")
    states = []
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)

    def put(keys, *args):
        states.append((gate.state("req"), gate.may_bind(7)))
        return [1] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = put
    thread = _make_store_sending_thread(store)
    thread.add_stored_request("ukv-export:h")
    thread._handle_request(_handoff_req())
    assert states == [(GateState.IN_FLIGHT, False)]
    assert gate.state("req") is GateState.RELEASED and gate.may_bind(7)
    assert thread.stored_requests["ukv-export:h"] == 0
    assert not thread.take_export_failed("ukv-export:h")


def test_handoff_export_dropped_after_gate_timeout(tmp_path, monkeypatch):
    from vllm.v1.unified_kv import export_gate

    clock = _ManualClock()
    gate = export_gate.HandoffExportGate(5.0, clock=clock)
    monkeypatch.setattr(export_gate, "_GATE", gate)
    gate.hold(7, "req")
    clock.now = 6.0
    # The fuse released the binding: the consumer may already write back.
    assert gate.may_bind(7)

    w = _worker(tmp_path, monkeypatch, [["a"]])
    store = MagicMock()
    w.kv_send_thread = _make_store_sending_thread(store)
    w.submit_handoff_exports_now([_handoff_req()])
    w.kv_send_thread._handle_request(w.kv_send_thread.request_queue.get())
    store.batch_is_exist.assert_not_called()
    store.batch_put_from_multi_buffers.assert_not_called()
    sending, _ = w.get_finished(set(), MooncakeStoreConnectorMetadata(set(), set()))
    assert not sending
    meta = w.build_connector_worker_meta()
    assert meta.finished_exports == {"ukv-export:h": 1}
    assert meta.failed_exports == ("ukv-export:h",)


def test_handoff_exports_jump_the_send_queue(tmp_path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, [["a"]])
    w.kv_send_thread = _make_store_sending_thread(MagicMock())
    meta = MooncakeStoreConnectorMetadata(set(), set())
    for name in ("finalize-1", "finalize-2"):
        meta.add_request(
            scheduler.ReqMeta(
                req_id=name,
                token_len_chunk=16,
                block_ids=([1],),
                block_hashes=[b"x" * 4],
                can_save=True,
                is_export=True,
            )
        )
    meta.add_request(_handoff_req("handoff-1"))
    with patch.object(worker.torch.cuda, "Event"):
        w.get_finished(set(), meta)
    w.submit_handoff_exports_now([_handoff_req("handoff-2", "req-2")])
    request_queue = w.kv_send_thread.request_queue
    order = [request_queue.get().req_id for _ in range(4)]
    assert order == ["handoff-1", "handoff-2", "finalize-1", "finalize-2"]
    assert request_queue.empty()


def test_store_hit_after_handoff_export_alone(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
        ExternalCachedBlockPool,
    )

    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler()
    hashes = [f"h{i}".encode() for i in range((PROMPT + 1024) // 16)]
    prefix = _Prefix(num_tokens=PROMPT)
    prefix.block_hashes = hashes[: PROMPT // 16]
    assert sched.on_unified_kv_handoff(prefix)
    [meta] = sched.pop_pending_handoff_exports()

    # The keys that one write stores, per (group, chunk hash).
    coord = sched._export_coord
    stored = set()
    for g_idx, (group, mask) in enumerate(
        zip(coord.kv_cache_groups, meta.page_masks, strict=True)
    ):
        spec = group.kv_cache_spec
        chunk_hashes = coord.block_hashes_for_spec(meta.block_hashes, spec)
        for page in range(BOUNDARY // spec.block_size):
            if mask is None or mask[page]:
                stored.add((g_idx, bytes(chunk_hashes[page])))
    pool = ExternalCachedBlockPool(stored)

    def hit(num_tokens):
        _, length = coord.find_longest_cache_hit(
            hashes[: num_tokens // 16], num_tokens - 1, pool
        )
        return length

    # A follow-up turn hits the whole prompt; one that diverged earlier hits
    # the last trailing checkpoint below its fork.
    assert hit(PROMPT + 512) == BOUNDARY
    assert hit(10000) == 8192


def test_multiconnector_forwards_handoff_hooks():
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    nixl, store = MagicMock(), MagicMock()
    nixl.on_unified_kv_handoff.return_value = False
    store.on_unified_kv_handoff.return_value = True
    nixl.pop_pending_handoff_exports.return_value = None
    store.pop_pending_handoff_exports.return_value = ["export"]
    multi = object.__new__(MultiConnector)
    multi._connectors = [nixl, store]

    assert multi.on_unified_kv_handoff("prefix")
    nixl.on_unified_kv_handoff.assert_called_once_with("prefix")
    store.on_unified_kv_handoff.assert_called_once_with("prefix")
    multi.hold_peer_fetch_binding("req")
    nixl.hold_peer_fetch_binding.assert_called_once_with("req")
    store.hold_peer_fetch_binding.assert_called_once_with("req")
    exports = multi.pop_pending_handoff_exports()
    assert exports == (None, ["export"])
    multi.submit_handoff_exports_now(exports)
    nixl.submit_handoff_exports_now.assert_not_called()
    store.submit_handoff_exports_now.assert_called_once_with(["export"])
    multi.apply_peer_fetch_installs_now({7: ((1,),)}, (3,), {7: "req"})
    nixl.apply_peer_fetch_installs_now.assert_called_once_with(
        {7: ((1,),)}, (3,), {7: "req"}
    )
    store.pop_pending_handoff_exports.return_value = None
    assert multi.pop_pending_handoff_exports() is None


# ---- checkpoint tails written in the step that computes them --------------- #


def _checkpoint_tail(segment, pages=(), missing=0, num_tokens=PROMPT):
    lease = _Lease(({}, {page: 100 + page for page in pages}))
    lease.pins = [object()] if pages else []
    request = SimpleNamespace(request_id="p-request", num_prompt_tokens=num_tokens)
    return SimpleNamespace(
        request=request,
        request_id="p-request",
        segment=segment,
        lease=lease,
        missing_pages=missing,
        block_hashes=[f"h{i}".encode() for i in range(num_tokens // 16)],
    )


def test_step_export_selects_only_window_state_tails():
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255])
    assert sched.on_unified_kv_checkpoint_tail(tail)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert meta.req_id.startswith("ukv-export:p-request:ckpt4096:")
    assert (meta.is_export, meta.handoff_of, meta.token_len_chunk) == (
        True,
        None,
        4096,
    )
    full, window = meta.page_masks
    assert (len(full), full.pages) == (64, ())
    assert (len(window), window.pages) == (256, (255,))
    # Only the hashes the selected pages are keyed by travel.
    assert len(meta.block_hashes) == 256
    assert meta.block_hashes[255] == b"h255"
    with pytest.raises(KeyError):
        meta.block_hashes[254]
    assert sched._exports[meta.req_id].phase == "step"


def test_step_pin_released_only_after_all_workers_finish(caplog_vllm):
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255])
    sched.on_unified_kv_checkpoint_tail(tail)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    sched.update_connector_worker_meta(MooncakeStoreWorkerMetadata({meta.req_id: 1}))
    assert tail.lease.released == 0 and sched.has_pending_exports()
    sched.update_connector_worker_meta(MooncakeStoreWorkerMetadata({meta.req_id: 1}))
    assert tail.lease.released == 1 and not sched.has_pending_exports()
    assert "Mooncake checkpoint done: request=p-request segment=4096" in (
        caplog_vllm.text
    )
    assert "Mooncake export done" not in caplog_vllm.text
    sched.request_finished(tail.request, ())
    assert (
        "Mooncake checkpoint summary: request=p-request segments=1 written=1 "
        "failed=0 phase=step"
    ) in caplog_vllm.text


def test_step_export_failure_keeps_pin_and_retries(caplog_vllm):
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255])
    sched.on_unified_kv_checkpoint_tail(tail)
    # The summary waits for the export still in flight.
    sched.request_finished(tail.request, ())
    for attempt in (1, 2, 3):
        [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
        assert sched._exports[meta.req_id].attempts == attempt
        assert tail.lease.released == 0
        _finish_on_every_worker(sched, meta.req_id, failed=[meta.req_id])
    assert tail.lease.released == 1
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert "attempt=3 phase=step" in caplog_vllm.text
    assert (
        "Mooncake checkpoint gave up: request=p-request segment=4096 attempts=3"
    ) in caplog_vllm.text
    assert "segments=1 written=0 failed=1 phase=step" in caplog_vllm.text


def test_step_export_retry_succeeds(caplog_vllm):
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255])
    sched.on_unified_kv_checkpoint_tail(tail)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    _finish_on_every_worker(sched, meta.req_id, failed=[meta.req_id])
    [again] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert again is meta and tail.lease.released == 0
    _finish_on_every_worker(sched, meta.req_id)
    assert tail.lease.released == 1
    sched.request_finished(tail.request, ())
    assert "segments=1 written=1 failed=0 phase=step" in caplog_vllm.text


def test_step_export_skips_an_incomplete_tail(caplog_vllm):
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255], missing=1)
    assert sched.on_unified_kv_checkpoint_tail(tail)
    assert tail.lease.released == 1
    assert not sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert "missing_pages=1 phase=step" in caplog_vllm.text
    sched.request_finished(tail.request, ())
    assert "segments=1 written=0 failed=1 phase=step" in caplog_vllm.text


def test_leaked_step_pins_expire(monkeypatch, caplog_vllm):
    clock = _ManualClock()
    monkeypatch.setattr(scheduler.time, "monotonic", clock)
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[255])
    sched.on_unified_kv_checkpoint_tail(tail)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    clock.now = scheduler._CHECKPOINT_PIN_TTL_S + 1
    sched.build_connector_meta(SchedulerOutput.make_empty())
    assert tail.lease.released == 1 and not sched.has_pending_exports()
    assert "Mooncake checkpoint expired: request=p-request" in caplog_vllm.text
    # A late completion of the expired export is ignored.
    _finish_on_every_worker(sched, meta.req_id)
    assert tail.lease.released == 1


def test_step_export_without_save_on_finalize_declines():
    sched = _export_scheduler(save_on_finalize=False)
    assert not sched.on_unified_kv_checkpoint_tail(_checkpoint_tail(4096, [255]))


def test_step_export_saves_only_the_sparse_pages(tmp_path, monkeypatch):
    sched = _export_scheduler()
    tail = _checkpoint_tail(4096, pages=[254, 255])
    sched.on_unified_kv_checkpoint_tail(tail)
    [meta] = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    # The window group's worker-side view: block size 16, pages 254 and 255.
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    store.batch_put_from_multi_buffers.side_effect = lambda keys, *_: [1] * len(keys)
    thread = _make_store_sending_thread(store)
    db = thread.token_databases[0]
    meta.page_masks = (meta.page_masks[1],)
    meta.block_ids = (meta.block_ids[1],)
    assert db.block_size == 16
    thread.add_stored_request(meta.req_id)
    thread._handle_request(meta)
    keys, addrs = store.batch_put_from_multi_buffers.call_args.args[:2]
    assert [key.rsplit("@", 1)[-1] for key in keys] == [
        b"h254".hex(),
        b"h255".hex(),
    ]
    assert addrs == [[0x1000 + 354 * 256], [0x1000 + 355 * 256]]
    assert not thread.take_export_failed(meta.req_id)


def test_store_hit_at_checkpoint_from_step_write_alone(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
        ExternalCachedBlockPool,
    )

    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    sched = _export_scheduler()
    coord = sched._export_coord
    hashes = [f"h{i}".encode() for i in range(PROMPT // 16)]
    # The full group's pages, which the handoff export stores.
    stored = {(0, bytes(hashes[(page + 1) * 4 - 1])) for page in range(BOUNDARY // 64)}

    def hit(num_tokens):
        _, length = coord.find_longest_cache_hit(
            hashes[: num_tokens // 16], num_tokens - 1, ExternalCachedBlockPool(stored)
        )
        return length

    # Without the window tails no checkpoint is complete.
    assert hit(10000) == 0
    for segment in (4096, 8192):
        tail = _checkpoint_tail(segment, pages=[segment // 16 - 1])
        sched.on_unified_kv_checkpoint_tail(tail)
    metas = sched.build_connector_meta(SchedulerOutput.make_empty()).requests
    for meta in metas:
        for g_idx, (group, mask) in enumerate(
            zip(coord.kv_cache_groups, meta.page_masks, strict=True)
        ):
            chunk_hashes = coord.block_hashes_for_spec(
                meta.block_hashes, group.kv_cache_spec
            )
            stored.update((g_idx, bytes(chunk_hashes[page])) for page in mask.pages)
    assert hit(10000) == 8192
    assert hit(6000) == 4096


def test_handoff_export_unchanged_with_step_write_on(monkeypatch):
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "4096")
    masks = []
    for step_write in ("0", "1"):
        monkeypatch.setenv("UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE", step_write)
        reset_unified_kv_config_cache()
        sched = _export_scheduler(c4a=True)
        prefix = _Prefix(num_tokens=PROMPT)
        assert sched.on_unified_kv_handoff(prefix)
        [meta] = sched.pop_pending_handoff_exports()
        assert meta.handoff_of == "p-request"
        masks.append((prefix.masks, meta.page_masks, meta.token_len_chunk))
    assert masks[0] == masks[1]


def test_multiconnector_gives_a_checkpoint_tail_to_one_taker():
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    nixl, store, other = MagicMock(), MagicMock(), MagicMock()
    nixl.on_unified_kv_checkpoint_tail.return_value = False
    store.on_unified_kv_checkpoint_tail.return_value = True
    multi = object.__new__(MultiConnector)
    multi._connectors = [nixl, store, other]
    assert multi.on_unified_kv_checkpoint_tail("tail")
    store.on_unified_kv_checkpoint_tail.assert_called_once_with("tail")
    other.on_unified_kv_checkpoint_tail.assert_not_called()
    multi._connectors = [nixl]
    assert not multi.on_unified_kv_checkpoint_tail("tail")


def test_handoff_export_skips_pinning_and_saving_externally_loaded_prefix():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
        LoadSpec,
    )

    sched = _export_scheduler(c4a=True)
    req = SimpleNamespace(
        request_id="p-request",
        all_token_ids=list(range(200)),
        block_hashes=[f"h{i}".encode() for i in range(16)],
        _had_kv_load_failure=False,
    )
    blocks = SimpleNamespace(get_block_ids=lambda: ([], [], []))
    sched.load_specs["p-request"] = LoadSpec(
        vllm_cached_tokens=0, kvpool_cached_tokens=128, can_load=False
    )
    sched.update_state_after_alloc(req, blocks, num_external_tokens=128)
    assert sched._ext_loaded_tokens["p-request"] == 128

    prefix = _Prefix(num_tokens=200, block_sizes=(64, 64, 16))
    prefix.request = req
    assert sched.on_unified_kv_handoff(prefix)
    [meta] = sched.pop_pending_handoff_exports()
    # 200 aligned to lcm=64 -> 192 tokens (3 pages of 64); first 128 tokens
    # (2 pages) were just loaded from external store, so only page 2 is pinned!
    assert meta.token_len_chunk == 192
    assert meta.page_masks[0] == [False, False, True]
    assert meta.page_masks[1] == [False, False, True]
    assert meta.block_ids[0] == [0, 0, 1]
    assert meta.block_ids[1] == [0, 0, 1]
    # Window group is untouched by prefix skipping (matches full export mask).
    assert meta.page_masks[2][-1] is True

    # When a load failure occurred on the request, fallback pins all 3 pages.
    req_fail = SimpleNamespace(
        request_id="p-request",
        all_token_ids=list(range(200)),
        block_hashes=[f"h{i}".encode() for i in range(16)],
        _had_kv_load_failure=True,
    )
    sched.load_specs["p-request"] = LoadSpec(
        vllm_cached_tokens=0, kvpool_cached_tokens=128, can_load=False
    )
    sched.update_state_after_alloc(req_fail, blocks, num_external_tokens=128)
    prefix_fail = _Prefix(num_tokens=200, block_sizes=(64, 64, 16))
    prefix_fail.request = req_fail
    assert sched.on_unified_kv_handoff(prefix_fail)
    [meta_fail] = sched.pop_pending_handoff_exports()
    assert meta_fail.block_ids[0] == [1, 1, 1]
    assert meta_fail.block_ids[1] == [1, 1, 1]
    assert meta.page_masks[2] == meta_fail.page_masks[2]

