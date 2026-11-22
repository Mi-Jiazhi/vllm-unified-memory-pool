# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker-side token-buffer bookkeeping (ids, directory reset, row map)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.unified_kv import token_buffer as tb_module
from vllm.v1.unified_kv.token_buffer import (
    NUM_STATS,
    STAT_NAMES,
    TokenBuffer,
    register_token_buffer_layer,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _three_layers(monkeypatch):
    monkeypatch.setattr(tb_module, "_LAYER_ORDINALS", {})
    for layer in range(3):
        register_token_buffer_layer(f"model.layers.{layer}.attn")


def _buffer(max_ids: int = 4, max_rows: int = 6) -> TokenBuffer:
    return TokenBuffer(
        slots=32,
        page_block=16,
        max_ids=max_ids,
        max_rows=max_rows,
        policy="lru",
        decay=0.7,
        device=torch.device("cpu"),
    )


def test_layer_ordinals_follow_registration_order():
    assert register_token_buffer_layer("model.layers.1.attn") == 1
    assert register_token_buffer_layer("model.layers.9.attn") == 3
    assert tb_module.num_token_buffer_layers() == 4


def test_tables_are_sized_for_ids_layers_and_slots():
    tables = _buffer().tables()
    assert tables.tags.shape == (4, 3, 32)
    assert (tables.tags == -1).all()
    assert tables.blocks.shape == (4, 2)
    assert tables.row_ids.shape == (6,)
    assert tables.stats.shape == (3, NUM_STATS) == (3, len(STAT_NAMES))


def test_assign_resets_the_directory_and_records_blocks():
    buffer = _buffer()
    tables = buffer.tables()
    tables.tags.fill_(7)
    first = buffer.assign("a", [40, 41])
    assert first is not None
    assert (tables.tags[first] == -1).all()
    assert tables.blocks[first].tolist() == [40, 41]
    # Other ids keep their directory.
    assert (tables.tags[[i for i in range(4) if i != first]] == 7).all()


def test_ids_are_reused_after_release_and_reassign_replaces():
    buffer = _buffer(max_ids=2)
    a = buffer.assign("a", [1, 2])
    b = buffer.assign("b", [3, 4])
    assert {a, b} == {0, 1}
    assert buffer.assign("c", [5, 6]) is None
    buffer.release("a")
    assert buffer.assign("c", [5, 6]) == a
    # A resumed request brings new blocks: its old id is released first.
    again = buffer.assign("b", [7, 8])
    assert again == b
    assert buffer.tables().blocks[again].tolist() == [7, 8]


def test_assign_rejects_a_wrong_block_count():
    with pytest.raises(ValueError, match="expected 2"):
        _buffer().assign("a", [1, 2, 3])


def test_sync_rows_maps_batch_rows_to_ids():
    buffer = _buffer()
    a = buffer.assign("a", [1, 2])
    b = buffer.assign("b", [3, 4])
    buffer.sync_rows(["b", None, "x", "a"])
    assert buffer.tables().row_ids.tolist() == [b, -1, -1, a, -1, -1]
    # Unchanged batch: no rewrite.
    buffer.tables().row_ids.fill_(9)
    buffer.sync_rows(["b", None, "x", "a"])
    assert buffer.tables().row_ids.tolist() == [9] * 6
    # Releasing an id invalidates the cached map.
    buffer.release("b")
    buffer.sync_rows(["b", None, "x", "a"])
    assert buffer.tables().row_ids.tolist() == [-1, -1, -1, a, -1, -1]


def test_active_follows_the_minimum_batch():
    assert _buffer().active(1)
    gated = TokenBuffer(
        slots=32,
        page_block=16,
        max_ids=4,
        max_rows=6,
        policy="lrfu",
        decay=0.7,
        device=torch.device("cpu"),
        min_batch=64,
    )
    assert not gated.active(63)
    assert gated.active(64)


def _placed(fill_mode: str) -> TokenBuffer:
    return TokenBuffer(
        slots=32,
        page_block=16,
        max_ids=4,
        max_rows=6,
        policy="lru",
        decay=0.7,
        device=torch.device("cpu"),
        fill_mode=fill_mode,
    )


def test_only_non_final_layers_move_their_fill():
    inline = _buffer()
    assert not inline.saves_candidates
    assert not any(inline.forks_fill(layer) for layer in range(3))
    assert not any(inline.defers_fill(layer) for layer in range(3))
    stream, merged = _placed("stream"), _placed("merged")
    assert stream.saves_candidates and merged.saves_candidates
    assert [stream.forks_fill(layer) for layer in range(3)] == [True, True, False]
    assert not any(stream.defers_fill(layer) for layer in range(3))
    assert [merged.defers_fill(layer) for layer in range(3)] == [True, True, False]
    assert not any(merged.forks_fill(layer) for layer in range(3))
    # Nothing pending: draining is a no-op.
    stream.drain_fill()
    merged.drain_fill()


def test_unknown_fill_mode_is_rejected():
    with pytest.raises(ValueError, match="fill mode"):
        _placed("later")


def test_drain_launches_a_deferred_fill_inline():
    launched = []
    ext = SimpleNamespace(tokbuf_fill=lambda *args: launched.append(args))
    buffer = _placed("merged")
    args = tuple(range(20))
    buffer.defer_fill(ext, args, None)
    with pytest.raises(AssertionError, match="never launched"):
        buffer.defer_fill(ext, args, None)
    deferred = buffer.take_deferred_fill()
    assert deferred.merged_args == (0, 1, 2, 3, 4, 7, 8, 17)
    assert buffer.take_deferred_fill() is None
    buffer.defer_fill(ext, args, None)
    buffer.drain_fill()
    assert launched == [args]
    assert buffer.take_deferred_fill() is None


def test_candidates_are_persistent_per_layer_and_shape():
    buffer = _buffer()
    first = buffer.candidates(0, 4, 8)
    assert first.shape == (4, 8) and first.dtype == torch.int32
    assert buffer.candidates(0, 4, 8) is first
    assert buffer.candidates(1, 4, 8) is not first
    assert buffer.candidates(0, 2, 8) is not first


def test_sync_rows_rejects_more_rows_than_covered():
    with pytest.raises(ValueError, match="covers 6"):
        _buffer().sync_rows(["r"] * 7)


def test_runner_binds_ids_along_scheduler_events():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    buffer = _buffer()
    runner = SimpleNamespace(_get_unified_kv_token_buffer=lambda: buffer)
    buffer.assign("done", [1, 2])
    buffer.assign("preempted", [3, 4])
    output = SimpleNamespace(
        finished_req_ids={"done"},
        preempted_req_ids={"preempted"},
        unified_kv_tokbuf_block_ids={"new": [5, 6]},
    )
    GPUModelRunner._update_unified_kv_token_buffer(runner, output)
    assert buffer.buffer_id("done") is None
    assert buffer.buffer_id("preempted") is None
    new_id = buffer.buffer_id("new")
    assert new_id is not None
    assert buffer.tables().blocks[new_id].tolist() == [5, 6]


def test_deferred_fork_fill_flush_and_discard(monkeypatch):
    from vllm.v1.unified_kv.token_buffer import (
        flush_deferred_tokbuf_fill,
        set_token_buffer,
    )

    buffer = _placed("stream")
    events: list[str] = []
    set_token_buffer(buffer)
    try:
        monkeypatch.setenv("UNIFIED_KV_TOKBUF_FILL_HOOK", "post_moe")
        buffer.defer_fork_fill(lambda: events.append("forked"))
        # Wrong hook does nothing.
        flush_deferred_tokbuf_fill("post_ar1")
        assert events == []
        # Matching hook flushes once.
        flush_deferred_tokbuf_fill("post_moe")
        assert events == ["forked"]
        flush_deferred_tokbuf_fill("post_moe")
        assert events == ["forked"]

        # join_fill auto-flushes any still-pending deferred fork.
        buffer.defer_fork_fill(lambda: events.append("joined"))
        buffer.join_fill()
        assert events == ["forked", "joined"]

        # discard drops without invoking.
        buffer.defer_fork_fill(lambda: events.append("dropped"))
        buffer.discard_deferred_fork_fill()
        buffer.join_fill()
        assert events == ["forked", "joined"]
    finally:
        set_token_buffer(None)
