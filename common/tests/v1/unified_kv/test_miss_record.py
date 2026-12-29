# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode miss recorder driven through the model-agnostic layer entry."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.unified_kv import miss_record
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

LAYERS = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
ROWS, WIDTH = 3, 8


def _meta(step: int, request_ids=("a", "b", "c")) -> SimpleNamespace:
    return SimpleNamespace(
        token_to_req_indices=torch.arange(ROWS, dtype=torch.int32, device="cuda"),
        num_prefills=0,
        unified_kv_request_ids=request_ids,
        unified_kv_request_generations=(0, 0, 1),
        unified_kv_prompt_lens=(3000, 3001, 3002),
        unified_kv_seq_lens_cpu=tuple(3100 + step + r for r in range(ROWS)),
    )


@pytest.fixture
def unified_kv_off(monkeypatch):
    # The dump records the replacement config, which must parse.
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


def test_records_each_layer_of_a_window_of_steps(tmp_path, monkeypatch, unified_kv_off):
    from vllm.v1.unified_kv import worker_lru

    monkeypatch.setattr(miss_record, "_STEPS", 2)
    monkeypatch.setattr(miss_record, "_MIN_BS", ROWS)
    monkeypatch.setattr(miss_record, "_MAX_ROWS", 4)
    monkeypatch.setattr(miss_record, "_NATIVE_SETTLE_S", 0.0)
    monkeypatch.setattr(worker_lru, "cpp_worker_lru_module", lambda: None)
    recorder = miss_record.MissRecorder(str(tmp_path))
    rng = np.random.default_rng(0)
    fed = {}
    # The third step's first layer closes the two-step window.
    for step in range(3):
        for layer, name in enumerate(LAYERS):
            topk = rng.integers(-1, 4096, (ROWS, WIDTH)).astype(np.int32)
            remote = rng.random((ROWS, WIDTH)) < 0.5
            fed[step, layer] = (topk, remote)
            recorder.observe_layer(
                name,
                lambda: list(LAYERS),
                torch.from_numpy(topk).cuda(),
                torch.from_numpy(remote).cuda(),
                _meta(step),
                64,
            )
    out = tmp_path / "rank0"
    deadline = time.monotonic() + 30
    while not (out / "meta.json").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["layers"] == LAYERS
    assert meta["storage_block_size"] == 64
    assert [s["seq_lens"] for s in meta["steps"]] == [
        [3100, 3101, 3102],
        [3101, 3102, 3103],
    ]
    topk = np.load(out / "topk.npy")
    remote = np.load(out / "remote.npy")
    assert topk.shape == (2, len(LAYERS), 4, WIDTH)
    for step in range(2):
        for layer in range(len(LAYERS)):
            want_topk, want_remote = fed[step, layer]
            np.testing.assert_array_equal(topk[step, layer, :ROWS], want_topk)
            np.testing.assert_array_equal(remote[step, layer, :ROWS], want_remote)
    token_to_req = np.load(out / "token_to_req.npy")
    np.testing.assert_array_equal(token_to_req[:, :ROWS], [[0, 1, 2]] * 2)
    assert (token_to_req[:, ROWS:] == -1).all()


def _wait_for(path, deadline_s: float = 30.0) -> None:
    deadline = time.monotonic() + deadline_s
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert path.exists(), path


def test_rearms_per_window_and_records_nonresident_flags(
    tmp_path, monkeypatch, unified_kv_off
):
    from vllm.v1.unified_kv import worker_lru

    monkeypatch.setattr(miss_record, "_STEPS", 2)
    monkeypatch.setattr(miss_record, "_MIN_BS", ROWS)
    monkeypatch.setattr(miss_record, "_MAX_ROWS", 4)
    monkeypatch.setattr(miss_record, "_WINDOWS", 2)
    monkeypatch.setattr(miss_record, "_NATIVE_SETTLE_S", 0.0)
    monkeypatch.setattr(worker_lru, "cpp_worker_lru_module", lambda: None)
    recorder = miss_record.MissRecorder(str(tmp_path))
    rng = np.random.default_rng(1)
    pages, block = 16, 64
    resident_table = torch.zeros((ROWS, pages), dtype=torch.int32, device="cuda")
    for window in range(2):
        ids = [f"w{window}-{r}" for r in range(ROWS)]
        if window:
            _wait_for(tmp_path / "w00" / "rank0" / "meta.json")
            deadline = time.monotonic() + 30
            while recorder._state != "armed" and time.monotonic() < deadline:
                time.sleep(0.05)
            assert recorder._state == "armed"
            # The first window's requests, still decoding, do not reopen it.
            recorder.observe_layer(
                LAYERS[0],
                lambda: list(LAYERS),
                torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda"),
                torch.zeros((ROWS, WIDTH), dtype=torch.bool, device="cuda"),
                _meta(99, ["w0-0", "w1-1", "w1-2"]),
                block,
                block_table=resident_table,
            )
            assert recorder._state == "armed"
        fed = {}
        for step in range(3):
            table = rng.integers(-1, 100, (ROWS, pages)).astype(np.int32)
            for layer, name in enumerate(LAYERS):
                topk = rng.integers(-1, pages * block, (ROWS, WIDTH)).astype(np.int32)
                page = np.clip(topk // block, 0, pages - 1)
                nonresident = (np.take_along_axis(table, page, 1) < 0) & (topk >= 0)
                remote = nonresident & (rng.random((ROWS, WIDTH)) < 0.5)
                fed[step, layer] = (topk, remote, nonresident)
                recorder.observe_layer(
                    name,
                    lambda: list(LAYERS),
                    torch.from_numpy(topk).cuda(),
                    torch.from_numpy(remote).cuda(),
                    _meta(10 * window + step, ids),
                    block,
                    block_table=torch.from_numpy(table).cuda(),
                )
        out = tmp_path / f"w{window:02d}" / "rank0"
        _wait_for(out / "meta.json")
        meta = json.loads((out / "meta.json").read_text())
        assert meta["window"] == window
        assert [s["request_ids"] for s in meta["steps"]] == [ids, ids]
        assert [s["seq_lens"][0] for s in meta["steps"]] == [
            3100 + 10 * window,
            3101 + 10 * window,
        ]
        topk = np.load(out / "topk.npy")
        remote = np.load(out / "remote.npy")
        nonresident = np.load(out / "nonresident.npy")
        for step in range(2):
            for layer in range(len(LAYERS)):
                want_topk, want_remote, want_nonres = fed[step, layer]
                np.testing.assert_array_equal(topk[step, layer, :ROWS], want_topk)
                np.testing.assert_array_equal(remote[step, layer, :ROWS], want_remote)
                np.testing.assert_array_equal(
                    nonresident[step, layer, :ROWS], want_nonres
                )
    assert recorder._state == "done"
    assert not (tmp_path / "rank0").exists()
