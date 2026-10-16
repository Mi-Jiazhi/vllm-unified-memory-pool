# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-buffer detect/fill kernels against the reference semantics."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.token_buffer import (
    NUM_STATS,
    POLICY_LRFU,
    POLICY_LRU,
    SCALE_BYTES,
    TOKEN_BYTES,
    VALUE_BYTES,
    reference_detect,
    reference_fill,
)

EXT = detect_kernel_module()
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or EXT is None or not hasattr(EXT, "tokbuf_fill"),
    reason="needs CUDA and the token-buffer detect extension",
)

PAGE = 16
NUM_REQS = 6
NUM_ROWS = 8  # two padded rows
PAGES_PER_REQ = 40
WIDTH = 64
SLOTS = 32
NUM_LAYERS = 3
LAYER = 1
NUM_IDS = 8
KV_BLOCKS = 400
# The KV view of one layer inside a bundle block, as the worker builds it.
KV_PAGE_BYTES = 9792
KV_STRIDE = NUM_LAYERS * KV_PAGE_BYTES
STAGING_PAGES = 256
STAGING_STRIDE = 9344
LOG2_DECAY = math.log2(0.7)


def _layer_view(buffer: torch.Tensor, offset: int, stride: int) -> torch.Tensor:
    return torch.as_strided(
        buffer,
        (buffer.numel() // stride, PAGE, TOKEN_BYTES),
        (stride, TOKEN_BYTES, 1),
        storage_offset=offset,
    )


def _layer_pages(buffer: np.ndarray, offset: int, stride: int) -> np.ndarray:
    pages = buffer.reshape(-1, stride)
    return pages[:, offset : offset + PAGE * TOKEN_BYTES]


class Scenario:
    """Random decode step with partial residency and a populated buffer."""

    def __init__(self, seed: int, policy: int):
        rng = np.random.default_rng(seed)
        self.policy = policy
        self.topk = np.full((NUM_ROWS, WIDTH), -1, np.int32)
        for row in range(NUM_REQS):
            count = WIDTH - int(rng.integers(0, 8))
            self.topk[row, :count] = rng.choice(
                PAGES_PER_REQ * PAGE, count, replace=False
            )
        self.token_to_req = np.arange(NUM_REQS, dtype=np.int32)
        self.is_valid = np.zeros(NUM_ROWS, bool)
        self.is_valid[:NUM_REQS] = True
        resident = rng.random((NUM_REQS, PAGES_PER_REQ + 8)) < 0.4
        block_ids = rng.permutation(np.arange(100, KV_BLOCKS))
        self.block_table = np.where(
            resident, block_ids[: resident.size].reshape(resident.shape), -1
        ).astype(np.int32)
        self.row_ids = np.full(NUM_REQS + 2, -1, np.int32)
        self.row_ids[:NUM_REQS] = [3, 0, 5, -1, 1, 6]
        self.seq_lens = (1000 + 7 * np.arange(NUM_REQS)).astype(np.int32)
        self.blocks = (
            np.arange(NUM_IDS * (SLOTS // PAGE), dtype=np.int32).reshape(NUM_IDS, -1)
            + 10
        )
        self.tags = np.full((NUM_IDS, NUM_LAYERS, SLOTS), -1, np.int32)
        self.last = rng.integers(0, 900, (NUM_IDS, NUM_LAYERS, SLOTS)).astype(np.int32)
        self.score = rng.uniform(0.1, 4.0, (NUM_IDS, NUM_LAYERS, SLOTS)).astype(
            np.float32
        )
        for req in range(NUM_REQS):
            buffer_id = self.row_ids[req]
            if buffer_id < 0:
                continue
            remote_tokens = [
                int(t)
                for t in rng.permutation(PAGES_PER_REQ * PAGE)
                if self.block_table[req, t // PAGE] < 0
            ]
            selected_remote = [
                int(t)
                for t in self.topk[req]
                if t >= 0 and self.block_table[req, t // PAGE] < 0
            ]
            resident_tokens = [
                int(t)
                for t in range(PAGES_PER_REQ * PAGE)
                if self.block_table[req, t // PAGE] >= 0
            ]
            chosen = selected_remote[: SLOTS // 3]
            chosen += [t for t in remote_tokens if t not in chosen][: SLOTS // 3]
            chosen += list(rng.choice(resident_tokens, 4, replace=False))
            slots = rng.choice(SLOTS, len(chosen), replace=False)
            for layer in range(NUM_LAYERS):
                self.tags[buffer_id, layer, slots] = chosen
        self.stats = np.zeros((NUM_LAYERS, NUM_STATS), np.int64)

    def directory(self):
        return dict(
            tags=self.tags,
            last=self.last,
            score=self.score,
            blocks=self.blocks,
            row_ids=self.row_ids,
            seq_lens=self.seq_lens,
            layer=LAYER,
            policy=self.policy,
            log2_decay=LOG2_DECAY,
            stats=self.stats,
        )


def _cuda(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).cuda()


def _gpu_directory(s: Scenario) -> dict[str, torch.Tensor]:
    return dict(
        tags=_cuda(s.tags),
        last=_cuda(s.last),
        score=_cuda(s.score),
        blocks=_cuda(s.blocks),
        row_ids=_cuda(s.row_ids),
        seq_lens=_cuda(s.seq_lens),
        stats=_cuda(s.stats),
    )


def _workspaces():
    i32 = dict(dtype=torch.int32, device="cuda")
    return (
        torch.empty((NUM_ROWS, WIDTH), **i32),
        torch.empty((NUM_ROWS, WIDTH), **i32),
        torch.empty((NUM_ROWS, WIDTH), **i32),
        torch.empty((NUM_ROWS, WIDTH), dtype=torch.uint8, device="cuda"),
        torch.empty((NUM_ROWS, WIDTH), **i32),
        torch.empty(NUM_ROWS, **i32),
    )


def _gpu_detect(
    s: Scenario,
    gpu: dict[str, torch.Tensor] | None,
    cand: torch.Tensor | None = None,
):
    page, local, remote, mask, glob, lens = _workspaces()
    args = (
        _cuda(s.topk),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        page,
        local,
        remote,
        mask,
        glob,
        lens,
        PAGE,
    )
    if gpu is None:
        EXT.detect_compact_global(*args)
    else:
        EXT.detect_compact_global_tokbuf(
            *args,
            gpu["tags"],
            gpu["last"],
            gpu["score"],
            gpu["blocks"],
            gpu["row_ids"],
            gpu["seq_lens"],
            gpu["stats"],
            LAYER,
            s.policy,
            LOG2_DECAY,
            cand,
        )
    torch.accelerator.synchronize()
    return {
        "page": page.cpu().numpy(),
        "local": local.cpu().numpy(),
        "remote": remote.cpu().numpy(),
        "mask": mask.cpu().numpy(),
        "global": glob.cpu().numpy(),
        "lens": lens.cpu().numpy(),
    }


def _assert_directory(s: Scenario, gpu: dict[str, torch.Tensor]):
    np.testing.assert_array_equal(gpu["tags"].cpu().numpy(), s.tags)
    np.testing.assert_array_equal(gpu["last"].cpu().numpy(), s.last)
    np.testing.assert_allclose(gpu["score"].cpu().numpy(), s.score, rtol=1e-6)
    np.testing.assert_array_equal(gpu["stats"].cpu().numpy(), s.stats)


def _assert_detect(got, want):
    for key in want:
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)


def _staging_plan(s: Scenario, mask: np.ndarray):
    """Emulate the staging map: compact per-request page lists -> slots."""
    remote_indices = np.full((NUM_ROWS, WIDTH), -1, np.int32)
    remote_lens = np.zeros(NUM_ROWS, np.int32)
    next_slot = 3
    for row in range(NUM_REQS):
        req = s.token_to_req[row]
        pages = sorted(
            {int(s.topk[row, c]) // PAGE for c in range(WIDTH) if mask[row, c]}
        )
        position = {page: next_slot + i for i, page in enumerate(pages)}
        next_slot += len(pages)
        k = 0
        for c in range(WIDTH):
            if mask[row, c]:
                t = int(s.topk[row, c])
                remote_indices[row, k] = position[t // PAGE] * PAGE + t % PAGE
                k += 1
        remote_lens[row] = k
        assert req == row
    assert next_slot <= STAGING_PAGES
    return remote_indices, remote_lens


@pytest.mark.parametrize("seed", [0, 1])
def test_detect_without_buffer_ids_matches_legacy_kernel(seed):
    s = Scenario(seed, POLICY_LRU)
    s.row_ids[:] = -1
    gpu = _gpu_directory(s)
    legacy = _gpu_detect(s, None)
    _assert_detect(_gpu_detect(s, gpu), legacy)
    _assert_detect(
        legacy,
        reference_detect(s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE),
    )
    assert not gpu["stats"].any()


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detect_resolves_buffered_tokens(seed, policy):
    s = Scenario(seed, policy)
    gpu = _gpu_directory(s)
    got = _gpu_detect(s, gpu)
    want = reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    _assert_detect(got, want)
    _assert_directory(s, gpu)
    assert s.stats[LAYER, 1] > 0, "scenario must produce buffer hits"
    # A hit leaves the miss set: the page is fetched only for other tokens.
    legacy = _gpu_detect(Scenario(seed, policy), None)
    assert got["mask"].sum() == legacy["mask"].sum() - s.stats[LAYER, 1]


def _fill_buffers(rng):
    kv = torch.from_numpy(
        rng.integers(0, 256, KV_BLOCKS * KV_STRIDE, dtype=np.uint8)
    ).cuda()
    staging = torch.from_numpy(
        rng.integers(0, 256, STAGING_PAGES * STAGING_STRIDE, dtype=np.uint8)
    ).cuda()
    return kv, staging


def _fill_args(s, gpu, topk, mask, remote_indices, remote_lens, kv, staging):
    return (
        topk,
        mask,
        _cuda(remote_indices),
        _cuda(remote_lens),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        _layer_view(kv, LAYER * KV_PAGE_BYTES, KV_STRIDE),
        _layer_view(staging, 0, STAGING_STRIDE),
        PAGE,
        gpu["tags"],
        gpu["last"],
        gpu["score"],
        gpu["blocks"],
        gpu["row_ids"],
        gpu["seq_lens"],
        gpu["stats"],
        LAYER,
        s.policy,
        LOG2_DECAY,
    )


def _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging):
    EXT.tokbuf_fill(
        *_fill_args(
            s,
            gpu,
            _cuda(s.topk),
            _cuda(detect["mask"]),
            remote_indices,
            remote_lens,
            kv,
            staging,
        )
    )
    torch.accelerator.synchronize()


def _reference_fill(s, detect, remote_indices, remote_lens, kv_np, staging_np):
    reference_fill(
        s.topk,
        detect["mask"],
        remote_indices,
        remote_lens,
        s.block_table,
        s.token_to_req,
        s.is_valid,
        PAGE,
        staging_pages=_layer_pages(staging_np, 0, STAGING_STRIDE),
        kv_pages=_layer_pages(kv_np, LAYER * KV_PAGE_BYTES, KV_STRIDE),
        **s.directory(),
    )


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fill_matches_reference_byte_for_byte(seed, policy):
    rng = np.random.default_rng(100 + seed)
    s = Scenario(seed, policy)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(rng)
    kv_np = kv.cpu().numpy().copy()
    staging_np = staging.cpu().numpy()

    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(s, detect, remote_indices, remote_lens, kv_np, staging_np)

    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 2] > 0 and s.stats[LAYER, 4] > 0
    assert s.stats[LAYER, 7] == 0


def test_fill_never_evicts_entries_hit_this_step():
    s = Scenario(3, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    tags_before = gpu["tags"].cpu().numpy().copy()
    last_after_detect = gpu["last"].cpu().numpy().copy()
    kv, staging = _fill_buffers(np.random.default_rng(7))
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    tags_after = gpu["tags"].cpu().numpy()
    for req in range(NUM_REQS):
        buffer_id = s.row_ids[req]
        if buffer_id < 0:
            continue
        hit = last_after_detect[buffer_id, LAYER] == s.seq_lens[req]
        hit &= tags_before[buffer_id, LAYER] >= 0
        assert hit.any()
        np.testing.assert_array_equal(
            tags_after[buffer_id, LAYER][hit], tags_before[buffer_id, LAYER][hit]
        )
    # Other layers' directories are untouched.
    for layer in range(NUM_LAYERS):
        if layer != LAYER:
            np.testing.assert_array_equal(tags_after[:, layer], tags_before[:, layer])


def test_fill_skips_rows_whose_remote_count_disagrees():
    s = Scenario(4, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    remote_lens[0] += 1
    kv, staging = _fill_buffers(np.random.default_rng(8))
    kv_np = kv.cpu().numpy().copy()
    reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 7] == 1


def test_filled_tokens_hit_next_step_with_the_staged_bytes():
    s = Scenario(5, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(np.random.default_rng(9))
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    inserted = int(gpu["stats"][LAYER, 2])
    assert inserted > 0

    # Remember where each missing token was staged.
    staged_at = {}
    for row in range(NUM_REQS):
        k = 0
        for c in range(WIDTH):
            if detect["mask"][row, c]:
                staged_at[(row, int(s.topk[row, c]))] = int(remote_indices[row, k])
                k += 1

    s.seq_lens += 1
    gpu["seq_lens"] = _cuda(s.seq_lens)
    gpu["stats"].zero_()
    nxt = _gpu_detect(s, gpu)
    assert int(gpu["stats"][LAYER, 1]) >= inserted

    kv_np = kv.cpu().numpy()
    staging_np = staging.cpu().numpy()
    kv_pages = _layer_pages(kv_np, LAYER * KV_PAGE_BYTES, KV_STRIDE)
    staging_pages = _layer_pages(staging_np, 0, STAGING_STRIDE)
    checked = 0
    for row in range(NUM_REQS):
        local = [
            int(t)
            for c, t in enumerate(s.topk[row])
            if t >= 0 and not nxt["mask"][row, c]
        ]
        for t, slot in zip(local, nxt["global"][row, : nxt["lens"][row]]):
            source = staged_at.get((row, t))
            if source is None or s.block_table[row, t // PAGE] >= 0:
                continue
            src_page, src_off = divmod(source, PAGE)
            dst_page, dst_off = divmod(int(slot), PAGE)
            scale = PAGE * VALUE_BYTES
            np.testing.assert_array_equal(
                kv_pages[dst_page, dst_off * VALUE_BYTES : (dst_off + 1) * VALUE_BYTES],
                staging_pages[
                    src_page, src_off * VALUE_BYTES : (src_off + 1) * VALUE_BYTES
                ],
            )
            np.testing.assert_array_equal(
                kv_pages[
                    dst_page,
                    scale + dst_off * SCALE_BYTES : scale + (dst_off + 1) * SCALE_BYTES,
                ],
                staging_pages[
                    src_page,
                    scale + src_off * SCALE_BYTES : scale + (src_off + 1) * SCALE_BYTES,
                ],
            )
            checked += 1
    assert checked >= inserted


SENTINEL = -7


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
def test_detect_saves_the_tokens_it_leaves_remote(policy):
    s = Scenario(6, policy)
    gpu = _gpu_directory(s)
    cand = torch.full((NUM_ROWS, WIDTH), SENTINEL, dtype=torch.int32, device="cuda")
    got = _gpu_detect(s, gpu, cand)
    want = reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    _assert_detect(got, want)
    _assert_directory(s, gpu)
    remote = want["mask"].astype(bool)
    assert remote.any()
    cand = cand.cpu().numpy()
    np.testing.assert_array_equal(cand[remote], s.topk[remote])
    assert (cand[~remote] == SENTINEL).all()


def _created_event(stream: torch.cuda.Stream) -> torch.cuda.Event:
    event = torch.cuda.Event()
    event.record(stream)
    return event


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
def test_side_stream_fill_from_candidates_matches_reference(policy):
    rng = np.random.default_rng(200)
    s = Scenario(7, policy)
    gpu = _gpu_directory(s)
    cand = torch.empty((NUM_ROWS, WIDTH), dtype=torch.int32, device="cuda")
    detect = _gpu_detect(s, gpu, cand)
    reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(rng)
    kv_np = kv.cpu().numpy().copy()
    final_staging = torch.from_numpy(
        rng.integers(0, 256, staging.numel(), dtype=np.uint8)
    ).cuda()
    side = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
    fork, done = _created_event(side), _created_event(side)
    args = _fill_args(
        s, gpu, cand, _cuda(detect["mask"]), remote_indices, remote_lens, kv, staging
    )
    torch.accelerator.synchronize()

    # The staged bytes land on the current stream behind a long sleep; only
    # the fork edge keeps the side-stream fill from reading the stale ones.
    torch.cuda._sleep(50_000_000)
    staging.copy_(final_staging)
    EXT.tokbuf_fill(*args, side.cuda_stream, fork.cuda_event, done.cuda_event)
    EXT.wait_event(done.cuda_event)
    kv_after = kv.clone()
    torch.accelerator.synchronize()

    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, final_staging.cpu().numpy()
    )
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv_after.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 2] > 0


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1])
def test_merged_detect_and_deferred_fill_match_reference(seed, policy):
    if not hasattr(EXT, "detect_fill_tokbuf"):
        pytest.skip("extension predates the merged detect/fill launch")
    rng = np.random.default_rng(300 + seed)
    s = Scenario(10 + seed, policy)
    next_layer = LAYER + 1
    gpu = _gpu_directory(s)
    cand = torch.empty((NUM_ROWS, WIDTH), dtype=torch.int32, device="cuda")
    detect = _gpu_detect(s, gpu, cand)
    reference_detect(
        s.topk, s.block_table, s.token_to_req, s.is_valid, PAGE, **s.directory()
    )
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(rng)
    kv_np = kv.cpu().numpy().copy()
    fill_args = _fill_args(
        s, gpu, cand, _cuda(detect["mask"]), remote_indices, remote_lens, kv, staging
    )

    # The next layer's indexer selects other tokens; the shared top-k buffer
    # the deferred fill would have read now holds them.
    next_topk = Scenario(50 + seed, policy).topk
    page, local, remote, mask, glob, lens = _workspaces()
    next_cand = torch.empty((NUM_ROWS, WIDTH), dtype=torch.int32, device="cuda")
    EXT.detect_fill_tokbuf(
        _cuda(next_topk),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        page,
        local,
        remote,
        mask,
        glob,
        lens,
        PAGE,
        gpu["tags"],
        gpu["last"],
        gpu["score"],
        gpu["blocks"],
        gpu["row_ids"],
        gpu["seq_lens"],
        gpu["stats"],
        next_layer,
        s.policy,
        LOG2_DECAY,
        next_cand,
        *(fill_args[i] for i in (0, 1, 2, 3, 4, 7, 8)),
        LAYER,
    )
    torch.accelerator.synchronize()

    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )
    want = reference_detect(
        next_topk,
        s.block_table,
        s.token_to_req,
        s.is_valid,
        PAGE,
        **{**s.directory(), "layer": next_layer},
    )
    got = {
        "page": page.cpu().numpy(),
        "local": local.cpu().numpy(),
        "remote": remote.cpu().numpy(),
        "mask": mask.cpu().numpy(),
        "global": glob.cpu().numpy(),
        "lens": lens.cpu().numpy(),
    }
    _assert_detect(got, want)
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    remote_next = want["mask"].astype(bool)
    np.testing.assert_array_equal(
        next_cand.cpu().numpy()[remote_next], next_topk[remote_next]
    )
    assert s.stats[LAYER, 2] > 0 and s.stats[next_layer, 1] > 0


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("missing", [1, 13, 32, 33, 150])
def test_full_size_victim_selection_matches_reference(missing, policy):
    """256 slots (eight warp runs): fast selection up to 32 inserts, else sort."""
    rng = np.random.default_rng(1000 + missing + 7 * policy)
    rows, width, slots, pages = 4, 256, 256, 64
    now = 1000
    tokens = pages * PAGE
    block_table = np.full((rows, pages), -1, np.int32)
    row_ids = np.arange(rows, dtype=np.int32)
    tags = np.full((rows, NUM_LAYERS, slots), -1, np.int32)
    # LRU ties: only a dozen distinct ages, plus entries hit this step.
    last = rng.integers(now - 12, now + 1, (rows, NUM_LAYERS, slots)).astype(np.int32)
    score = rng.uniform(0.1, 4.0, (rows, NUM_LAYERS, slots)).astype(np.float32)
    topk = np.full((rows, width), -1, np.int32)
    mask = np.zeros((rows, width), np.uint8)
    remote_indices = np.full((rows, width), -1, np.int32)
    candidate_pages = pages * 3 // 4
    for row in range(rows):
        order = rng.permutation(tokens)
        candidates = order[order // PAGE < candidate_pages][:missing]
        buffered = np.setdiff1d(order, candidates, assume_unique=True)
        filled = slots - 9  # a few empty entries sort first
        tags[row, LAYER, rng.permutation(slots)[:filled]] = rng.permutation(buffered)[
            :filled
        ]
        topk[row, :missing] = candidates
        mask[row, :missing] = 1
        remote_indices[row, :missing] = rng.choice(
            STAGING_PAGES * PAGE, missing, replace=False
        )
        # Some buffered pages became resident: their entries invalidate.
        resident = rng.choice(np.arange(candidate_pages, pages), 4, replace=False)
        block_table[row, resident] = rng.integers(100, KV_BLOCKS, len(resident))
    remote_lens = np.full(rows, missing, np.int32)
    s = SimpleNamespace(
        block_table=block_table,
        token_to_req=np.arange(rows, dtype=np.int32),
        is_valid=np.ones(rows, bool),
        policy=policy,
        topk=topk,
    )
    blocks = np.arange(rows * (slots // PAGE), dtype=np.int32).reshape(rows, -1) + 10
    seq_lens = np.full(rows, now, np.int32)
    stats = np.zeros((NUM_LAYERS, NUM_STATS), np.int64)
    gpu = dict(
        tags=_cuda(tags),
        last=_cuda(last),
        score=_cuda(score),
        blocks=_cuda(blocks),
        row_ids=_cuda(row_ids),
        seq_lens=_cuda(seq_lens),
        stats=_cuda(stats),
    )
    kv, staging = _fill_buffers(rng)
    kv_np = kv.cpu().numpy().copy()
    EXT.tokbuf_fill(
        *_fill_args(
            s, gpu, _cuda(topk), _cuda(mask), remote_indices, remote_lens, kv, staging
        )
    )
    torch.accelerator.synchronize()
    reference_fill(
        topk,
        mask,
        remote_indices,
        remote_lens,
        block_table,
        s.token_to_req,
        s.is_valid,
        PAGE,
        tags=tags,
        last=last,
        score=score,
        blocks=blocks,
        row_ids=row_ids,
        seq_lens=seq_lens,
        layer=LAYER,
        policy=policy,
        log2_decay=LOG2_DECAY,
        stats=stats,
        staging_pages=_layer_pages(staging.cpu().numpy(), 0, STAGING_STRIDE),
        kv_pages=_layer_pages(kv_np, LAYER * KV_PAGE_BYTES, KV_STRIDE),
    )
    np.testing.assert_array_equal(gpu["tags"].cpu().numpy(), tags)
    np.testing.assert_array_equal(gpu["last"].cpu().numpy(), last)
    np.testing.assert_allclose(gpu["score"].cpu().numpy(), score, rtol=1e-6)
    np.testing.assert_array_equal(gpu["stats"].cpu().numpy(), stats)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert stats[LAYER, 2] == rows * missing
    assert stats[LAYER, 4] > 0


def test_side_stream_fill_of_an_empty_batch_still_forks():
    s = Scenario(8, POLICY_LRU)
    gpu = _gpu_directory(s)
    kv, staging = _fill_buffers(np.random.default_rng(10))
    empty = torch.empty((0, WIDTH), dtype=torch.int32, device="cuda")
    args = list(
        _fill_args(
            s,
            gpu,
            empty,
            torch.empty((0, WIDTH), dtype=torch.uint8, device="cuda"),
            s.topk,
            s.token_to_req,
            kv,
            staging,
        )
    )
    args[2] = empty
    args[3] = torch.empty(0, dtype=torch.int32, device="cuda")
    side = torch.cuda.Stream()
    fork, done = _created_event(side), _created_event(side)
    marker = torch.zeros(1, device="cuda")
    torch.accelerator.synchronize()
    torch.cuda._sleep(20_000_000)
    marker.fill_(1)
    EXT.tokbuf_fill(*args, side.cuda_stream, fork.cuda_event, done.cuda_event)
    with torch.cuda.stream(side):
        seen = marker.clone()
    torch.accelerator.synchronize()
    assert seen.item() == 1
    assert done.query()
    assert not gpu["stats"].any()
