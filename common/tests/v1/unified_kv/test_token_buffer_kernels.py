# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-buffer detect/fill kernels against the reference semantics.

Cases run on the DeepSeek V4 geometry (16-token pages whose 576-byte value
rows precede their 8-byte scale rows) and on DeepSeek V3.2's (64-token pages
of contiguous 656-byte rows, 2048-wide top-k).
"""

import dataclasses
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
    VALUE_BYTES,
    reference_detect,
    reference_fill,
)

EXT = detect_kernel_module()
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or EXT is None or not hasattr(EXT, "tokbuf_fill"),
    reason="needs CUDA and the token-buffer detect extension",
)

NUM_LAYERS = 3
LAYER = 1
NUM_IDS = 8
KV_BLOCKS = 400
STAGING_PAGES = 256
LOG2_DECAY = math.log2(0.7)
ROW_IDS = (3, 0, 5, -1, 1, 6)


@dataclasses.dataclass(frozen=True)
class Geometry:
    """One model's paged KV and decode shapes."""

    name: str
    page: int
    width: int
    slots: int
    value_bytes: int
    scale_bytes: int
    pages_per_req: int
    num_reqs: int
    # The KV view of one layer inside a bundle block, as the worker builds it.
    kv_page_bytes: int
    staging_stride: int

    @property
    def num_rows(self) -> int:
        return self.num_reqs + 2  # two padded rows

    @property
    def token_bytes(self) -> int:
        return self.value_bytes + self.scale_bytes

    @property
    def kv_stride(self) -> int:
        return NUM_LAYERS * self.kv_page_bytes

    @property
    def layout(self) -> dict[str, int]:
        return {"value_bytes": self.value_bytes, "scale_bytes": self.scale_bytes}

    @property
    def segments(self) -> tuple[tuple[int, int], ...]:
        """(page offset, bytes per token) of each region a token occupies."""
        if self.scale_bytes == 0:
            return ((0, self.value_bytes),)
        return (
            (0, self.value_bytes),
            (self.page * self.value_bytes, self.scale_bytes),
        )

    def replace(self, **changes) -> "Geometry":
        name = "-".join([self.name, *(f"{k}{v}" for k, v in changes.items())])
        return dataclasses.replace(self, name=name, **changes)


DSV4 = Geometry(
    name="dsv4",
    page=16,
    width=64,
    slots=32,
    value_bytes=VALUE_BYTES,
    scale_bytes=SCALE_BYTES,
    pages_per_req=40,
    num_reqs=6,
    kv_page_bytes=9792,
    staging_stride=9344,
)
# 512 B fp8 NoPE + 16 B fp32 scales + 128 B bf16 RoPE per token.
DSV32 = Geometry(
    name="dsv32",
    page=64,
    width=2048,
    slots=256,
    value_bytes=656,
    scale_bytes=0,
    pages_per_req=48,
    num_reqs=4,
    kv_page_bytes=64 * 656 + 512,
    staging_stride=64 * 656,
)
GEOMETRIES = pytest.mark.parametrize("geo", [DSV4, DSV32], ids=lambda g: g.name)


def _layer_view(geo: Geometry, buffer: torch.Tensor, offset: int, stride: int):
    return torch.as_strided(
        buffer,
        (buffer.numel() // stride, geo.page, geo.token_bytes),
        (stride, geo.token_bytes, 1),
        storage_offset=offset,
    )


def _layer_pages(
    geo: Geometry, buffer: np.ndarray, offset: int, stride: int
) -> np.ndarray:
    pages = buffer.reshape(-1, stride)
    return pages[:, offset : offset + geo.page * geo.token_bytes]


class Scenario:
    """Random decode step with partial residency and a populated buffer."""

    def __init__(self, geo: Geometry, seed: int, policy: int):
        page, slots, num_reqs = geo.page, geo.slots, geo.num_reqs
        rng = np.random.default_rng(seed)
        self.geo = geo
        self.policy = policy
        self.topk = np.full((geo.num_rows, geo.width), -1, np.int32)
        for row in range(num_reqs):
            count = geo.width - int(rng.integers(0, 8))
            self.topk[row, :count] = rng.choice(
                geo.pages_per_req * page, count, replace=False
            )
        self.token_to_req = np.arange(num_reqs, dtype=np.int32)
        self.is_valid = np.zeros(geo.num_rows, bool)
        self.is_valid[:num_reqs] = True
        resident = rng.random((num_reqs, geo.pages_per_req + 8)) < 0.4
        # Resident pages never alias the buffer blocks below.
        first_block = max(100, 10 + NUM_IDS * (slots // page))
        block_ids = rng.permutation(np.arange(first_block, KV_BLOCKS))
        self.block_table = np.where(
            resident, block_ids[: resident.size].reshape(resident.shape), -1
        ).astype(np.int32)
        self.row_ids = np.full(num_reqs + 2, -1, np.int32)
        self.row_ids[:num_reqs] = ROW_IDS[:num_reqs]
        self.seq_lens = (1000 + 7 * np.arange(num_reqs)).astype(np.int32)
        self.blocks = (
            np.arange(NUM_IDS * (slots // page), dtype=np.int32).reshape(NUM_IDS, -1)
            + 10
        )
        self.tags = np.full((NUM_IDS, NUM_LAYERS, slots), -1, np.int32)
        self.last = rng.integers(0, 900, (NUM_IDS, NUM_LAYERS, slots)).astype(np.int32)
        self.score = rng.uniform(0.1, 4.0, (NUM_IDS, NUM_LAYERS, slots)).astype(
            np.float32
        )
        for req in range(num_reqs):
            buffer_id = self.row_ids[req]
            if buffer_id < 0:
                continue
            remote_tokens = [
                int(t)
                for t in rng.permutation(geo.pages_per_req * page)
                if self.block_table[req, t // page] < 0
            ]
            selected_remote = [
                int(t)
                for t in self.topk[req]
                if t >= 0 and self.block_table[req, t // page] < 0
            ]
            resident_tokens = [
                int(t)
                for t in range(geo.pages_per_req * page)
                if self.block_table[req, t // page] >= 0
            ]
            chosen = selected_remote[: slots // 3]
            chosen += [t for t in remote_tokens if t not in chosen][: slots // 3]
            chosen += list(rng.choice(resident_tokens, 4, replace=False))
            chosen_slots = rng.choice(slots, len(chosen), replace=False)
            for layer in range(NUM_LAYERS):
                self.tags[buffer_id, layer, chosen_slots] = chosen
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

    def reference_detect(self, topk: np.ndarray | None = None, **overrides):
        return reference_detect(
            self.topk if topk is None else topk,
            self.block_table,
            self.token_to_req,
            self.is_valid,
            self.geo.page,
            **{**self.directory(), **overrides},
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


def _workspaces(geo: Geometry, rows: int | None = None):
    i32 = dict(dtype=torch.int32, device="cuda")
    rows = geo.num_rows if rows is None else rows
    shape = (rows, geo.width)
    return (
        torch.empty(shape, **i32),
        torch.empty(shape, **i32),
        torch.empty(shape, **i32),
        torch.empty(shape, dtype=torch.uint8, device="cuda"),
        torch.empty(shape, **i32),
        torch.empty(rows, **i32),
    )


def _detect_outputs(page, local, remote, mask, glob, lens):
    return {
        "page": page.cpu().numpy(),
        "local": local.cpu().numpy(),
        "remote": remote.cpu().numpy(),
        "mask": mask.cpu().numpy(),
        "global": glob.cpu().numpy(),
        "lens": lens.cpu().numpy(),
    }


def _gpu_detect(
    s: Scenario,
    gpu: dict[str, torch.Tensor] | None,
    cand: torch.Tensor | None = None,
):
    workspaces = _workspaces(s.geo, s.topk.shape[0])
    args = (
        _cuda(s.topk),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        *workspaces,
        s.geo.page,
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
    return _detect_outputs(*workspaces)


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
    geo = s.geo
    remote_indices = np.full((geo.num_rows, geo.width), -1, np.int32)
    remote_lens = np.zeros(geo.num_rows, np.int32)
    next_slot = 3
    for row in range(geo.num_reqs):
        req = s.token_to_req[row]
        pages = sorted(
            {int(s.topk[row, c]) // geo.page for c in range(geo.width) if mask[row, c]}
        )
        position = {page: next_slot + i for i, page in enumerate(pages)}
        next_slot += len(pages)
        k = 0
        for c in range(geo.width):
            if mask[row, c]:
                t = int(s.topk[row, c])
                remote_indices[row, k] = (
                    position[t // geo.page] * geo.page + t % geo.page
                )
                k += 1
        remote_lens[row] = k
        assert req == row
    assert next_slot <= STAGING_PAGES
    return remote_indices, remote_lens


def _token_staging_plan(s: Scenario, mask: np.ndarray, full_pages: int = 2):
    """Emulate token-addressed staging (copy_mode 9): each request's
    ``full_pages`` most-selected miss pages whole, one slot each, the other
    pages' remote tokens packed by rank after every whole page, so rows of
    one page straddle slots."""
    geo = s.geo
    remote_indices = np.full((geo.num_rows, geo.width), -1, np.int32)
    remote_lens = np.zeros(geo.num_rows, np.int32)
    # (row, page, staged rows, whole) in plan order
    staged: list[tuple[int, int, list[int], bool]] = []
    for row in range(geo.num_reqs):
        rows_by_page: dict[int, set[int]] = {}
        for c in range(geo.width):
            if mask[row, c]:
                t = int(s.topk[row, c])
                rows_by_page.setdefault(t // geo.page, set()).add(t % geo.page)
        widened = sorted(rows_by_page, key=lambda p: (-len(rows_by_page[p]), p))
        for page in sorted(rows_by_page):
            whole = page in widened[:full_pages]
            rows = list(range(geo.page)) if whole else sorted(rows_by_page[page])
            staged.append((row, page, rows, whole))
    whole_slots = sum(whole for *_, whole in staged)
    first, whole_seen, packed = {}, 0, whole_slots * geo.page + 3
    for row, page, rows, whole in staged:
        if whole:
            first[(row, page)] = whole_seen * geo.page
            whole_seen += 1
        else:
            first[(row, page)] = packed
            packed += len(rows)
    assert packed <= STAGING_PAGES * geo.page
    rank = {
        (row, page, r): first[(row, page)] + i
        for row, page, rows, _ in staged
        for i, r in enumerate(rows)
    }
    straddles = 0
    for row, page, rows, whole in staged:
        start = first[(row, page)]
        last = start + len(rows) - 1
        straddles += not whole and start // geo.page != last // geo.page
    assert straddles > 0, "the plan must stage rows across slot boundaries"
    for row in range(geo.num_reqs):
        k = 0
        for c in range(geo.width):
            if mask[row, c]:
                t = int(s.topk[row, c])
                remote_indices[row, k] = rank[(row, t // geo.page, t % geo.page)]
                k += 1
        remote_lens[row] = k
    return remote_indices, remote_lens


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
def test_fill_reads_token_addressed_staging(policy):
    """The fill reads a staged token wherever its index points, in both
    segments of that slot, so token-addressed (packed) staging needs no fill
    change: the result matches the reference byte for byte."""
    rng = np.random.default_rng(31)
    s = Scenario(DSV4, 3, policy)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    s.reference_detect()
    remote_indices, remote_lens = _token_staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(DSV4, rng)
    kv_np = kv.cpu().numpy().copy()
    staging_np = staging.cpu().numpy()

    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(s, detect, remote_indices, remote_lens, kv_np, staging_np)

    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 2] > 0


@pytest.mark.parametrize("seed", [0, 1])
@GEOMETRIES
def test_detect_without_buffer_ids_matches_legacy_kernel(geo, seed):
    s = Scenario(geo, seed, POLICY_LRU)
    s.row_ids[:] = -1
    gpu = _gpu_directory(s)
    legacy = _gpu_detect(s, None)
    _assert_detect(_gpu_detect(s, gpu), legacy)
    _assert_detect(
        legacy,
        reference_detect(s.topk, s.block_table, s.token_to_req, s.is_valid, geo.page),
    )
    assert not gpu["stats"].any()


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1, 2])
@GEOMETRIES
def test_detect_resolves_buffered_tokens(geo, seed, policy):
    s = Scenario(geo, seed, policy)
    gpu = _gpu_directory(s)
    got = _gpu_detect(s, gpu)
    want = s.reference_detect()
    _assert_detect(got, want)
    _assert_directory(s, gpu)
    assert s.stats[LAYER, 1] > 0, "scenario must produce buffer hits"
    # A hit leaves the miss set: the page is fetched only for other tokens.
    legacy = _gpu_detect(Scenario(geo, seed, policy), None)
    assert got["mask"].sum() == legacy["mask"].sum() - s.stats[LAYER, 1]


def _fill_buffers(geo: Geometry, rng):
    kv = torch.from_numpy(
        rng.integers(0, 256, KV_BLOCKS * geo.kv_stride, dtype=np.uint8)
    ).cuda()
    staging = torch.from_numpy(
        rng.integers(0, 256, STAGING_PAGES * geo.staging_stride, dtype=np.uint8)
    ).cuda()
    return kv, staging


def _fill_args(s, gpu, topk, mask, remote_indices, remote_lens, kv, staging):
    geo = s.geo
    return (
        topk,
        mask,
        _cuda(remote_indices),
        _cuda(remote_lens),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        _layer_view(geo, kv, LAYER * geo.kv_page_bytes, geo.kv_stride),
        _layer_view(geo, staging, 0, geo.staging_stride),
        geo.page,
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


def _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging, **layout):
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
        ),
        **(layout or s.geo.layout),
    )
    torch.accelerator.synchronize()


def _reference_fill(s, detect, remote_indices, remote_lens, kv_np, staging_np):
    geo = s.geo
    reference_fill(
        s.topk,
        detect["mask"],
        remote_indices,
        remote_lens,
        s.block_table,
        s.token_to_req,
        s.is_valid,
        geo.page,
        staging_pages=_layer_pages(geo, staging_np, 0, geo.staging_stride),
        kv_pages=_layer_pages(geo, kv_np, LAYER * geo.kv_page_bytes, geo.kv_stride),
        **geo.layout,
        **s.directory(),
    )


def _check_fill_matches_reference(geo, seed, policy):
    rng = np.random.default_rng(100 + seed)
    s = Scenario(geo, seed, policy)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    s.reference_detect()
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, rng)
    kv_np = kv.cpu().numpy().copy()
    staging_np = staging.cpu().numpy()

    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(s, detect, remote_indices, remote_lens, kv_np, staging_np)

    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 2] > 0 and s.stats[LAYER, 4] > 0
    assert s.stats[LAYER, 7] == 0


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1, 2])
@GEOMETRIES
def test_fill_matches_reference_byte_for_byte(geo, seed, policy):
    _check_fill_matches_reference(geo, seed, policy)


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("slots", [64, 128, 512, 1024])
def test_dsv32_fill_matches_reference_across_buffer_sizes(slots, policy):
    _check_fill_matches_reference(DSV32.replace(slots=slots), 3, policy)


def test_fill_defaults_to_the_deepseek_v4_layout():
    runs = []
    for layout in ({}, DSV4.layout):
        s = Scenario(DSV4, 11, POLICY_LRFU)
        gpu = _gpu_directory(s)
        detect = _gpu_detect(s, gpu)
        remote_indices, remote_lens = _staging_plan(s, detect["mask"])
        kv, staging = _fill_buffers(DSV4, np.random.default_rng(12))
        args = _fill_args(
            s,
            gpu,
            _cuda(s.topk),
            _cuda(detect["mask"]),
            remote_indices,
            remote_lens,
            kv,
            staging,
        )
        EXT.tokbuf_fill(*args, **layout)
        torch.accelerator.synchronize()
        runs.append((kv.cpu().numpy(), gpu["tags"].cpu().numpy()))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])


def test_fill_rejects_a_cache_view_of_another_row_layout():
    s = Scenario(DSV4, 13, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(DSV4, np.random.default_rng(14))
    with pytest.raises(RuntimeError, match="must be shaped"):
        _run_fill(
            s, gpu, detect, remote_indices, remote_lens, kv, staging, **DSV32.layout
        )
    with pytest.raises(RuntimeError, match="multiple of 16"):
        _run_fill(
            s,
            gpu,
            detect,
            remote_indices,
            remote_lens,
            kv,
            staging,
            value_bytes=580,
            scale_bytes=4,
        )


@GEOMETRIES
def test_fill_never_evicts_entries_hit_this_step(geo):
    s = Scenario(geo, 3, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    tags_before = gpu["tags"].cpu().numpy().copy()
    last_after_detect = gpu["last"].cpu().numpy().copy()
    kv, staging = _fill_buffers(geo, np.random.default_rng(7))
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    tags_after = gpu["tags"].cpu().numpy()
    for req in range(geo.num_reqs):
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


@GEOMETRIES
def test_fill_skips_rows_whose_remote_count_disagrees(geo):
    s = Scenario(geo, 4, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    remote_lens[0] += 1
    kv, staging = _fill_buffers(geo, np.random.default_rng(8))
    kv_np = kv.cpu().numpy().copy()
    s.reference_detect()
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 7] == 1


@GEOMETRIES
def test_filled_tokens_hit_next_step_with_the_staged_bytes(geo):
    s = Scenario(geo, 5, POLICY_LRU)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, np.random.default_rng(9))
    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    inserted = int(gpu["stats"][LAYER, 2])
    assert inserted > 0

    # Remember where each missing token was staged.
    staged_at = {}
    for row in range(geo.num_reqs):
        k = 0
        for c in range(geo.width):
            if detect["mask"][row, c]:
                staged_at[(row, int(s.topk[row, c]))] = int(remote_indices[row, k])
                k += 1

    s.seq_lens += 1
    gpu["seq_lens"] = _cuda(s.seq_lens)
    gpu["stats"].zero_()
    nxt = _gpu_detect(s, gpu)
    assert int(gpu["stats"][LAYER, 1]) >= inserted

    kv_pages = _layer_pages(
        geo, kv.cpu().numpy(), LAYER * geo.kv_page_bytes, geo.kv_stride
    )
    staging_pages = _layer_pages(geo, staging.cpu().numpy(), 0, geo.staging_stride)
    checked = 0
    for row in range(geo.num_reqs):
        local = [
            int(t)
            for c, t in enumerate(s.topk[row])
            if t >= 0 and not nxt["mask"][row, c]
        ]
        for t, slot in zip(local, nxt["global"][row, : nxt["lens"][row]]):
            source = staged_at.get((row, t))
            if source is None or s.block_table[row, t // geo.page] >= 0:
                continue
            src_page, src_off = divmod(source, geo.page)
            dst_page, dst_off = divmod(int(slot), geo.page)
            for base, size in geo.segments:
                np.testing.assert_array_equal(
                    kv_pages[
                        dst_page, base + dst_off * size : base + (dst_off + 1) * size
                    ],
                    staging_pages[
                        src_page, base + src_off * size : base + (src_off + 1) * size
                    ],
                )
            checked += 1
    assert checked >= inserted


SENTINEL = -7


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@GEOMETRIES
def test_detect_saves_the_tokens_it_leaves_remote(geo, policy):
    s = Scenario(geo, 6, policy)
    gpu = _gpu_directory(s)
    cand = torch.full(
        (geo.num_rows, geo.width), SENTINEL, dtype=torch.int32, device="cuda"
    )
    got = _gpu_detect(s, gpu, cand)
    want = s.reference_detect()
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
@GEOMETRIES
def test_side_stream_fill_from_candidates_matches_reference(geo, policy):
    rng = np.random.default_rng(200)
    s = Scenario(geo, 7, policy)
    gpu = _gpu_directory(s)
    cand = torch.empty((geo.num_rows, geo.width), dtype=torch.int32, device="cuda")
    detect = _gpu_detect(s, gpu, cand)
    s.reference_detect()
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, rng)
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
    EXT.tokbuf_fill(
        *args, side.cuda_stream, fork.cuda_event, done.cuda_event, **geo.layout
    )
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
@GEOMETRIES
def test_merged_detect_and_deferred_fill_match_reference(geo, seed, policy):
    if not hasattr(EXT, "detect_fill_tokbuf"):
        pytest.skip("extension predates the merged detect/fill launch")
    rng = np.random.default_rng(300 + seed)
    s = Scenario(geo, 10 + seed, policy)
    next_layer = LAYER + 1
    gpu = _gpu_directory(s)
    cand = torch.empty((geo.num_rows, geo.width), dtype=torch.int32, device="cuda")
    detect = _gpu_detect(s, gpu, cand)
    s.reference_detect()
    remote_indices, remote_lens = _staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, rng)
    kv_np = kv.cpu().numpy().copy()
    fill_args = _fill_args(
        s, gpu, cand, _cuda(detect["mask"]), remote_indices, remote_lens, kv, staging
    )

    # The next layer's indexer selects other tokens; the shared top-k buffer
    # the deferred fill would have read now holds them.
    next_topk = Scenario(geo, 50 + seed, policy).topk
    workspaces = _workspaces(geo)
    next_cand = torch.empty((geo.num_rows, geo.width), dtype=torch.int32, device="cuda")
    EXT.detect_fill_tokbuf(
        _cuda(next_topk),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        *workspaces,
        geo.page,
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
        fill_value_bytes=geo.value_bytes,
        fill_scale_bytes=geo.scale_bytes,
    )
    torch.accelerator.synchronize()

    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )
    want = s.reference_detect(next_topk, layer=next_layer)
    _assert_detect(_detect_outputs(*workspaces), want)
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    remote_next = want["mask"].astype(bool)
    np.testing.assert_array_equal(
        next_cand.cpu().numpy()[remote_next], next_topk[remote_next]
    )
    assert s.stats[LAYER, 2] > 0 and s.stats[next_layer, 1] > 0


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("missing", [1, 13, 32, 33, 150])
@pytest.mark.parametrize(
    "geo",
    [
        DSV4.replace(width=256, slots=256),
        DSV32.replace(slots=256),
        DSV32.replace(slots=1024),
    ],
    ids=lambda g: g.name,
)
def test_full_size_victim_selection_matches_reference(geo, missing, policy):
    """256 slots (eight warp runs): fast selection up to 32 inserts, else sort.

    1024 slots always sort.
    """
    page, width, slots = geo.page, geo.width, geo.slots
    rng = np.random.default_rng(1000 + missing + 7 * policy)
    rows, pages = 4, 64
    now = 1000
    tokens = pages * page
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
        candidates = order[order // page < candidate_pages][:missing]
        buffered = np.setdiff1d(order, candidates, assume_unique=True)
        filled = slots - 9  # a few empty entries sort first
        tags[row, LAYER, rng.permutation(slots)[:filled]] = rng.permutation(buffered)[
            :filled
        ]
        topk[row, :missing] = candidates
        mask[row, :missing] = 1
        remote_indices[row, :missing] = rng.choice(
            STAGING_PAGES * page, missing, replace=False
        )
        # Some buffered pages became resident: their entries invalidate.
        resident = rng.choice(np.arange(candidate_pages, pages), 4, replace=False)
        block_table[row, resident] = rng.integers(100, KV_BLOCKS, len(resident))
    remote_lens = np.full(rows, missing, np.int32)
    s = SimpleNamespace(
        geo=geo,
        block_table=block_table,
        token_to_req=np.arange(rows, dtype=np.int32),
        is_valid=np.ones(rows, bool),
        policy=policy,
        topk=topk,
    )
    blocks = np.arange(rows * (slots // page), dtype=np.int32).reshape(rows, -1) + 10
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
    kv, staging = _fill_buffers(geo, rng)
    kv_np = kv.cpu().numpy().copy()
    EXT.tokbuf_fill(
        *_fill_args(
            s, gpu, _cuda(topk), _cuda(mask), remote_indices, remote_lens, kv, staging
        ),
        **geo.layout,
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
        page,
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
        staging_pages=_layer_pages(geo, staging.cpu().numpy(), 0, geo.staging_stride),
        kv_pages=_layer_pages(geo, kv_np, LAYER * geo.kv_page_bytes, geo.kv_stride),
        **geo.layout,
    )
    np.testing.assert_array_equal(gpu["tags"].cpu().numpy(), tags)
    np.testing.assert_array_equal(gpu["last"].cpu().numpy(), last)
    np.testing.assert_allclose(gpu["score"].cpu().numpy(), score, rtol=1e-6)
    np.testing.assert_array_equal(gpu["stats"].cpu().numpy(), stats)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert stats[LAYER, 2] == rows * missing
    assert stats[LAYER, 4] > 0


ROWS_PER_REQ = 3  # MTP with two draft tokens


def _mtp_scenario(geo: Geometry, seed: int, policy: int, pad_map: bool = False):
    """A speculative decoding step: ROWS_PER_REQ consecutive rows per request
    whose top-k overlap heavily, as neighbouring query positions' do."""
    s = Scenario(geo, seed, policy)
    rng = np.random.default_rng(500 + seed)
    rows = geo.num_reqs * ROWS_PER_REQ
    topk = np.full((rows + 2, geo.width), -1, np.int32)
    for req in range(geo.num_reqs):
        base = s.topk[req]
        others = np.setdiff1d(np.arange(geo.pages_per_req * geo.page), base)
        for k in range(ROWS_PER_REQ):
            row = base.copy()
            if k:
                cols = rng.choice(geo.width, geo.width // 5, replace=False)
                row[cols] = rng.choice(others, cols.size, replace=False)
            topk[req * ROWS_PER_REQ + k] = rng.permutation(row)
    s.topk = topk
    s.token_to_req = np.repeat(np.arange(geo.num_reqs, dtype=np.int32), ROWS_PER_REQ)
    if pad_map:
        # The V3.2 decoder maps padding rows to request 0.
        s.token_to_req = np.concatenate([s.token_to_req, np.zeros(2, np.int32)])
    s.is_valid = np.zeros(rows + 2, bool)
    s.is_valid[:rows] = True
    return s


def _request_staging_plan(s: Scenario, mask: np.ndarray):
    """Stage each request's remote pages once; all its rows index into them.

    Returns ``(remote_indices, remote_lens, staged_at)``, the last mapping
    ``(request, token)`` to its staging slot.
    """
    geo = s.geo
    rows = s.topk.shape[0]
    remote_indices = np.full((rows, geo.width), -1, np.int32)
    remote_lens = np.zeros(rows, np.int32)
    staged_at: dict[tuple[int, int], int] = {}
    next_page = 3
    for req in range(geo.num_reqs):
        req_rows = [
            row for row in range(rows) if s.is_valid[row] and s.token_to_req[row] == req
        ]
        pages = sorted(
            {
                int(s.topk[row, c]) // geo.page
                for row in req_rows
                for c in range(geo.width)
                if mask[row, c]
            }
        )
        position = {page: next_page + i for i, page in enumerate(pages)}
        next_page += len(pages)
        for row in req_rows:
            k = 0
            for c in range(geo.width):
                if mask[row, c]:
                    t = int(s.topk[row, c])
                    slot = position[t // geo.page] * geo.page + t % geo.page
                    remote_indices[row, k] = slot
                    staged_at[(req, t)] = slot
                    k += 1
            remote_lens[row] = k
    assert next_page <= STAGING_PAGES
    return remote_indices, remote_lens, staged_at


def _check_mtp_fill(s, gpu, kv, staging, staged_at, tags_before) -> int:
    """No token twice in a directory, and every entry this step filled holds
    its own token's staged bytes; returns how many entries it filled."""
    geo = s.geo
    kv_pages = _layer_pages(
        geo, kv.cpu().numpy(), LAYER * geo.kv_page_bytes, geo.kv_stride
    )
    staging_pages = _layer_pages(geo, staging.cpu().numpy(), 0, geo.staging_stride)
    tags = gpu["tags"].cpu().numpy()
    filled = 0
    for req in range(geo.num_reqs):
        buffer_id = s.row_ids[req]
        if buffer_id < 0:
            continue
        row = tags[buffer_id, LAYER]
        live = row[row >= 0]
        assert live.size == np.unique(live).size, f"request {req} buffers a twin"
        for slot, t in enumerate(row.tolist()):
            if t < 0 or t == tags_before[buffer_id, LAYER, slot]:
                continue
            src_page, src_off = divmod(staged_at[(req, t)], geo.page)
            dst_page = int(s.blocks[buffer_id, slot // geo.page])
            dst_off = slot % geo.page
            for base, size in geo.segments:
                np.testing.assert_array_equal(
                    kv_pages[
                        dst_page, base + dst_off * size : base + (dst_off + 1) * size
                    ],
                    staging_pages[
                        src_page, base + src_off * size : base + (src_off + 1) * size
                    ],
                    err_msg=f"request {req} slot {slot} token {t}",
                )
            filled += 1
    return filled


def _missing_twins(s, mask) -> int:
    """Remote columns whose token an earlier row of the request also misses."""
    rows = np.flatnonzero(s.is_valid)
    seen = set()
    twins = 0
    for row in rows:
        req = int(s.token_to_req[row])
        for t in s.topk[row][mask[row].astype(bool)].tolist():
            twins += (req, t) in seen
            seen.add((req, t))
    return twins


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@pytest.mark.parametrize("seed", [0, 1, 2])
@GEOMETRIES
def test_mtp_rows_fill_their_request_once(geo, seed, policy):
    """A request's rows share its directory: detect refreshes an entry they
    all hit once, one fill buffers each missing token once, and the kernels
    match the reference byte for byte."""
    assert EXT.tokbuf_fill_per_request
    rng = np.random.default_rng(600 + seed)
    s = _mtp_scenario(geo, seed, policy, pad_map=seed == 2)
    gpu = _gpu_directory(s)
    detect = _gpu_detect(s, gpu)
    _assert_detect(detect, s.reference_detect())
    _assert_directory(s, gpu)
    assert _missing_twins(s, detect["mask"]) > 0
    remote_indices, remote_lens, staged_at = _request_staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, rng)
    kv_np = kv.cpu().numpy().copy()
    tags_before = s.tags.copy()

    _run_fill(s, gpu, detect, remote_indices, remote_lens, kv, staging)
    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )

    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert _check_mtp_fill(s, gpu, kv, staging, staged_at, tags_before) > 0
    assert s.stats[LAYER, 7] == 0


@pytest.mark.parametrize("policy", [POLICY_LRU, POLICY_LRFU])
@GEOMETRIES
def test_mtp_merged_detect_and_deferred_fill_match_reference(geo, policy):
    if not hasattr(EXT, "detect_fill_tokbuf"):
        pytest.skip("extension predates the merged detect/fill launch")
    rng = np.random.default_rng(700)
    s = _mtp_scenario(geo, 3, policy)
    next_layer = LAYER + 1
    gpu = _gpu_directory(s)
    rows = s.topk.shape[0]
    cand = torch.empty((rows, geo.width), dtype=torch.int32, device="cuda")
    detect = _gpu_detect(s, gpu, cand)
    s.reference_detect()
    remote_indices, remote_lens, staged_at = _request_staging_plan(s, detect["mask"])
    kv, staging = _fill_buffers(geo, rng)
    kv_np = kv.cpu().numpy().copy()
    tags_before = s.tags.copy()
    fill_args = _fill_args(
        s, gpu, cand, _cuda(detect["mask"]), remote_indices, remote_lens, kv, staging
    )
    next_topk = _mtp_scenario(geo, 4, policy).topk
    workspaces = _workspaces(geo, rows)
    EXT.detect_fill_tokbuf(
        _cuda(next_topk),
        _cuda(s.block_table),
        _cuda(s.token_to_req),
        _cuda(s.is_valid),
        *workspaces,
        geo.page,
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
        torch.empty_like(cand),
        *(fill_args[i] for i in (0, 1, 2, 3, 4, 7, 8)),
        LAYER,
        fill_value_bytes=geo.value_bytes,
        fill_scale_bytes=geo.scale_bytes,
    )
    torch.accelerator.synchronize()

    _reference_fill(
        s, detect, remote_indices, remote_lens, kv_np, staging.cpu().numpy()
    )
    _assert_detect(
        _detect_outputs(*workspaces), s.reference_detect(next_topk, layer=next_layer)
    )
    _assert_directory(s, gpu)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert _check_mtp_fill(s, gpu, kv, staging, staged_at, tags_before) > 0


@pytest.fixture
def dsv32_decoder(monkeypatch):
    """A V3.2 split decoder bound to layer LAYER of a live token buffer."""
    from vllm.v1.unified_kv import token_buffer as tb_module
    from vllm.v1.unified_kv.sparse_mla_split import SparseMLAUnifiedKVDecoder

    names = [f"model.layers.{layer}.self_attn.attn" for layer in range(NUM_LAYERS)]
    monkeypatch.setattr(tb_module, "_LAYER_ORDINALS", {})
    for name in names:
        tb_module.register_token_buffer_layer(name)
    buffer = tb_module.TokenBuffer(
        slots=DSV32.slots,
        page_block=DSV32.page,
        max_ids=NUM_IDS,
        max_rows=DSV32.num_rows,
        policy="lru",
        decay=0.7,
        device=torch.device("cuda"),
        **DSV32.layout,
    )
    monkeypatch.setattr(tb_module, "_TOKEN_BUFFER", buffer)
    return SparseMLAUnifiedKVDecoder(names[LAYER], 1.0, 64), buffer


@pytest.mark.parametrize("fill_mode", ["inline", "stream"])
def test_dsv32_split_decoder_detects_and_fills_through_the_buffer(
    dsv32_decoder, fill_mode
):
    decoder, buffer = dsv32_decoder
    buffer.fill_mode = fill_mode
    s = Scenario(DSV32, 21, POLICY_LRU)
    tables = buffer.tables()
    for name in ("tags", "last", "score", "blocks", "row_ids"):
        getattr(tables, name).copy_(_cuda(getattr(s, name)))
    ukv = SimpleNamespace(
        num_decodes=DSV32.num_reqs,
        token_to_req=_cuda(s.token_to_req),
        is_valid=_cuda(s.is_valid),
        seq_lens=_cuda(s.seq_lens),
    )
    topk, block_table = _cuda(s.topk), _cuda(s.block_table)

    args = decoder._token_buffer_args(ukv)
    assert args is not None and args[7] == LAYER
    candidates = decoder._fill_candidates(args, topk)
    assert (candidates is not None) == (fill_mode == "stream")
    miss, glob, lens = decoder._detect(
        topk, block_table, ukv.token_to_req, ukv.is_valid, DSV32.page, args, candidates
    )
    torch.accelerator.synchronize()
    want = s.reference_detect()
    np.testing.assert_array_equal(miss.is_remote.cpu().numpy(), want["mask"])
    np.testing.assert_array_equal(glob.cpu().numpy(), want["global"])
    np.testing.assert_array_equal(lens.cpu().numpy(), want["lens"])
    assert s.stats[LAYER, 1] > 0

    remote_indices, remote_lens = _staging_plan(s, want["mask"])
    kv, staging = _fill_buffers(DSV32, np.random.default_rng(22))
    kv_np = kv.cpu().numpy().copy()
    # The staging provider hands the remote pass [tokens, 1, width] indices.
    prepared = SimpleNamespace(
        remote_indices=_cuda(remote_indices).unsqueeze(1),
        remote_lens=_cuda(remote_lens),
        staging_cache=_layer_view(DSV32, staging, 0, DSV32.staging_stride),
    )
    if candidates is not None:
        # The fill must not read the shared top-k buffer the next indexer
        # overwrites.
        topk.fill_(-1)
    decoder._fill_token_buffer(
        args,
        topk_indices=topk,
        candidates=candidates,
        miss=miss,
        prepared=prepared,
        block_table=block_table,
        ukv=ukv,
        local_cache=_layer_view(
            DSV32, kv, LAYER * DSV32.kv_page_bytes, DSV32.kv_stride
        ),
        page_block=DSV32.page,
    )
    assert (buffer._pending_fill is not None) == (fill_mode == "stream")
    buffer.drain_fill()
    assert buffer._pending_fill is None
    torch.accelerator.synchronize()
    _reference_fill(s, want, remote_indices, remote_lens, kv_np, staging.cpu().numpy())
    np.testing.assert_array_equal(tables.tags.cpu().numpy(), s.tags)
    np.testing.assert_array_equal(tables.stats.cpu().numpy(), s.stats)
    np.testing.assert_array_equal(kv.cpu().numpy(), kv_np)
    assert s.stats[LAYER, 2] > 0 and s.stats[LAYER, 7] == 0


def test_dsv32_split_decoder_pads_q_written_into_its_buffer_in_place(dsv32_decoder):
    decoder, _ = dsv32_decoder
    rows, heads, dim = 5, 32, 576
    q = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device="cuda")
    target = decoder.padded_q_target(rows, heads, dim, q.dtype, q.device)
    assert target is not None and target.shape == q.shape
    target.copy_(q)
    padded = decoder._padded_q(target)
    assert padded.data_ptr() == target.data_ptr()
    assert padded.shape == (rows, 1, 64, dim)
    torch.testing.assert_close(padded[:, 0, :heads], q, rtol=0, atol=0)
    assert not padded[:, 0, heads:].any()
    # A q from elsewhere is still copied into the same buffer.
    other = torch.randn_like(q)
    padded = decoder._padded_q(other)
    torch.testing.assert_close(padded[:, 0, :heads], other, rtol=0, atol=0)
    assert not padded[:, 0, heads:].any()
    assert decoder.padded_q_target(rows, 64, dim, q.dtype, q.device) is None


@pytest.mark.parametrize("remote", ["two_pass", "triton", "single"])
@pytest.mark.parametrize("with_io", [False, True])
@pytest.mark.parametrize("segment_fill", [False, True])
def test_dsv32_split_segment_graph_replays_io_and_fill(
    dsv32_decoder, monkeypatch, segment_fill, with_io, remote
):
    """The segment graph (with the caller's pre/post, the inline fill when
    folded in, and the fused Triton remote pass or the single pass when on)
    replays bit-exactly what the same launches do eagerly."""
    from vllm.v1.unified_kv import sparse_mla_split

    remote_triton = remote == "triton"
    monkeypatch.setattr(sparse_mla_split, "_SEGMENT_FILL", segment_fill)
    monkeypatch.setattr(sparse_mla_split, "REMOTE_ATTN_TRITON", remote_triton)
    monkeypatch.setattr(sparse_mla_split, "_SINGLE_PASS", remote == "single")
    monkeypatch.setattr(sparse_mla_split, "_single_pass_available", lambda: True)
    triton_calls = []
    remote_attn_merge = sparse_mla_split.remote_attn_merge
    monkeypatch.setattr(
        sparse_mla_split,
        "remote_attn_merge",
        lambda *a, **k: triton_calls.append(1) or remote_attn_merge(*a, **k),
    )
    decoder, buffer = dsv32_decoder
    s = Scenario(DSV32, 21, POLICY_LRU)
    tables = buffer.tables()
    for name in ("tags", "last", "score", "blocks", "row_ids"):
        getattr(tables, name).copy_(_cuda(getattr(s, name)))
    ukv = SimpleNamespace(
        num_decodes=DSV32.num_reqs,
        token_to_req=_cuda(s.token_to_req),
        is_valid=_cuda(s.is_valid),
        seq_lens=_cuda(s.seq_lens),
    )
    topk, block_table = _cuda(s.topk), _cuda(s.block_table)
    args = decoder._token_buffer_args(ukv)
    miss, glob, lens = decoder._detect(
        topk, block_table, ukv.token_to_req, ukv.is_valid, DSV32.page, args
    )
    remote_indices, remote_lens = _staging_plan(s, miss.is_remote.cpu().numpy())
    kv, staging = _fill_buffers(DSV32, np.random.default_rng(22))
    staging_cache = _layer_view(DSV32, staging, 0, DSV32.staging_stride)
    if remote_triton:
        # The Triton pass really attends the staged tokens: give them valid
        # fp8_ds_mla contents (finite fp8 values, positive scales).
        g = torch.Generator(device="cuda").manual_seed(23)
        shape = staging_cache.shape[:2]
        staging_cache[..., :512] = (
            (torch.randn((*shape, 512), generator=g, device="cuda") * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        staging_cache[..., 512:528] = torch.full((*shape, 4), 0.05, device="cuda").view(
            torch.uint8
        )
        staging_cache[..., 528:] = (
            (torch.randn((*shape, 64), generator=g, device="cuda") * 0.1)
            .to(torch.bfloat16)
            .view(torch.uint8)
        )
    kv_cache = _layer_view(DSV32, kv, LAYER * DSV32.kv_page_bytes, DSV32.kv_stride)
    wait_words = (11, 12, 13, 0, 10)
    in_stream_waits = []
    session = SimpleNamespace(
        _control_ptr=1,
        _request_ptr=2,
        wait_completion_in_stream=lambda: in_stream_waits.append(1),
        completion_wait_words=lambda: wait_words,
    )
    prepared = SimpleNamespace(
        ticket=SimpleNamespace(
            session=session,
            supports_in_graph_wait=True,
            mark_ordered_in_graph=lambda: None,
        ),
        remote_indices=_cuda(remote_indices).unsqueeze(1),
        remote_lens=_cuda(remote_lens),
        staging_cache=staging_cache,
        consumed_event=None,
    )
    fetch = sparse_mla_split._SplitFetch(
        context=None,
        provider=SimpleNamespace(
            wait_host=lambda prepared: None,
            release_after_current_stream=lambda prepared, **_: None,
        ),
        kv_cache=kv_cache,
        topk_indices=topk,
        block_table=block_table,
        page_block=DSV32.page,
        ukv=ukv,
        token_buffer_args=args,
        candidates=None,
        miss=miss,
        local_indices=glob,
        local_lens=lens,
        use_lengths=True,
        bg_copy_worker=None,
        prepared=prepared,
        async_pipeline=None,
        admission_plan=None,
    )

    def attend(q, cache, indices, lengths):
        # A capturable stand-in for FlashMLA that reads every input it gets.
        rows = q.shape[0]
        width = (indices.view(rows, -1).clamp(min=0) % 7).sum(-1).float()
        width += lengths.float() + cache[0, 0, :64].float().sum()
        out = q[..., :512] * 0.5 + width.view(rows, 1, 1, 1).to(q.dtype)
        lse = q[:, 0, :, :1].float() + width.view(rows, 1, 1) * 1e-3
        return out, lse

    single_calls = []

    def attend_single(
        q, cache, indices, lengths, staging, r_indices, r_lens, wait, out
    ):
        assert wait == wait_words
        single_calls.append(1)
        local, _ = attend(q, cache, indices, lengths)
        remote, _ = attend(q, staging, r_indices, r_lens)
        torch.add(local, remote, out=out)

    monkeypatch.setattr(decoder, "_attend", attend)
    monkeypatch.setattr(decoder, "_attend_single", attend_single)
    if segment_fill:
        monkeypatch.setattr(
            decoder,
            "_fill_token_buffer",
            lambda *a, **k: pytest.fail("the fill must run inside the segment"),
        )
    rows, heads, dim = DSV32.num_rows, 32, 576
    q_src = torch.empty(rows, heads, dim, dtype=torch.bfloat16, device="cuda")
    q = decoder.padded_q_target(rows, heads, dim, q_src.dtype, q_src.device)
    out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device="cuda")
    io = sparse_mla_split.SegmentIO(
        pre=lambda: torch.mul(q_src, 2, out=q),
        post=lambda result: torch.mul(result, 3, out=out),
        tensors=(q_src, out),
    )
    state = [tables.tags, tables.last, tables.score, tables.stats, kv]
    initial = [t.clone() for t in state]

    def run(graphed: bool):
        for t, init in zip(state, initial):
            t.copy_(init)
        out.zero_()
        decoder._segment_graphs.enabled = graphed
        if with_io:
            result = decoder._finish(q, fetch, io)
        else:
            io.pre()
            result = decoder._finish(q, fetch)
            io.post(result)
        torch.accelerator.synchronize()
        return [t.clone() for t in (result, out, *state)]

    for step in range(4):
        q_src.copy_(torch.randn_like(q_src, dtype=torch.float32) + step)
        want = run(graphed=False)
        got = run(graphed=True)
        for i, (g, w) in enumerate(zip(got, want)):
            assert torch.equal(g, w), f"step {step} output {i}"
    graphs = list(decoder._segment_graphs.graphs.values())
    assert len(graphs) == 1 and graphs[0] is not None
    assert want[5][LAYER, 2] > 0, "the scenario must fill the buffer"
    assert bool(triton_calls) == remote_triton
    assert bool(single_calls) == (remote == "single")
    assert bool(in_stream_waits) == (remote != "single")


@pytest.mark.parametrize("remote_triton", [False, True])
def test_dsv32_front_segment_publishes_from_the_graph(
    dsv32_decoder, monkeypatch, remote_triton
):
    """UNIFIED_KV_MLA_GRAPH_FRONT: detect_mark and publish_and_map run as the
    segment graph's first nodes, and each replay publishes with its round's
    fetch sequence and staging slot base, exactly as the eager run does."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )
    from vllm.v1.unified_kv import sparse_mla_split
    from vllm.v1.unified_kv.fused_publish import (
        FusedPublishLaunch,
        PublishReservation,
        fused_publish_accumulators,
        page_stride_for,
    )

    ext = unified_kv_mps_worker.load_extension()
    if not hasattr(ext, "update_fused_publish"):
        pytest.skip("peer-fetch extension predates update_fused_publish")
    monkeypatch.setattr(sparse_mla_split, "_SEGMENT_FILL", True)
    monkeypatch.setattr(sparse_mla_split, "REMOTE_ATTN_TRITON", remote_triton)
    decoder, buffer = dsv32_decoder
    decoder._segment_graphs.keep_graphs = True
    s = Scenario(DSV32, 24, POLICY_LRU)
    tables = buffer.tables()
    for name in ("tags", "last", "score", "blocks", "row_ids"):
        getattr(tables, name).copy_(_cuda(getattr(s, name)))
    ukv = SimpleNamespace(
        num_decodes=DSV32.num_reqs,
        token_to_req=_cuda(s.token_to_req),
        is_valid=_cuda(s.is_valid),
        seq_lens=_cuda(s.seq_lens),
    )
    topk, block_table = _cuda(s.topk), _cuda(s.block_table)
    args = decoder._token_buffer_args(ukv)
    kv, staging = _fill_buffers(DSV32, np.random.default_rng(25))
    staging_cache = _layer_view(DSV32, staging, 0, DSV32.staging_stride)
    g = torch.Generator(device="cuda").manual_seed(26)
    shape = staging_cache.shape[:2]
    staging_cache[..., :512] = (
        (torch.randn((*shape, 512), generator=g, device="cuda") * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    staging_cache[..., 512:528] = torch.full((*shape, 4), 0.05, device="cuda").view(
        torch.uint8
    )
    staging_cache[..., 528:] = (
        (torch.randn((*shape, 64), generator=g, device="cuda") * 0.1)
        .to(torch.bfloat16)
        .view(torch.uint8)
    )
    kv_cache = _layer_view(DSV32, kv, LAYER * DSV32.kv_page_bytes, DSV32.kv_stride)

    i32 = dict(dtype=torch.int32, device="cuda")
    rows = DSV32.num_rows
    control = torch.zeros(ext.control_bytes() // 4, **i32)
    request = torch.zeros(ext.request_bytes(), dtype=torch.uint8, device="cuda")
    session = SimpleNamespace(
        _control_ptr=control.data_ptr(),
        _request_ptr=request.data_ptr(),
        control_ptr=control.data_ptr(),
        wait_completion_in_stream=lambda: None,
    )
    token_to_request = torch.zeros(rows, **i32)
    token_to_request[: DSV32.num_reqs] = _cuda(s.token_to_req)
    prefill_ids = torch.arange(1, DSV32.num_reqs + 1, dtype=torch.int64).cuda()
    masks = torch.zeros(STAGING_PAGES, dtype=torch.int64, device="cuda")
    whole = torch.zeros(STAGING_PAGES, dtype=torch.uint8, device="cuda")
    offsets = torch.zeros(DSV32.num_reqs + 1, **i32)
    page_ids = torch.zeros(STAGING_PAGES, **i32)
    total = torch.zeros(1, **i32)
    plan_indices = torch.zeros((rows, DSV32.width), **i32)
    plan_counts = torch.zeros(rows, **i32)
    acc = fused_publish_accumulators(topk.device, page_stride_for(block_table.shape[1]))

    def fetch_for(fetch_seq: int, slot_base: int):
        reservation = PublishReservation(
            acc=acc,
            session=session,
            identity=None,
            fetch_seq=fetch_seq,
            layer_index=LAYER,
            num_requests=DSV32.num_reqs,
            token_to_request=token_to_request,
            prefill_request_ids=prefill_ids,
            full_pages_per_request=2,
            row_masks=True,
            flush_all=False,
            deferred=True,
        )
        miss, glob, lens, launch, written = sparse_mla_split.detect_split_launch(
            decoder._detect_ws,
            topk,
            block_table,
            ukv.token_to_req,
            ukv.is_valid,
            DSV32.page,
            args,
            None,
            reservation,
        )
        front = decoder._front_detect(
            launch,
            written,
            topk,
            block_table,
            ukv,
            args,
            None,
            reservation,
            DSV32.page,
        )
        capacity = STAGING_PAGES - slot_base
        mask_slice = masks[slot_base:]
        whole_slice = whole[slot_base:]

        def publish():
            ext.publish_and_map(
                acc.bitmap,
                acc.row_mask_acc,
                acc.selected_counts,
                acc.sync,
                acc.page_stride,
                offsets,
                page_ids,
                total,
                mask_slice,
                2,
                whole_slice,
                prefill_ids,
                DSV32.num_reqs,
                fetch_seq,
                LAYER,
                slot_base,
                control.data_ptr(),
                request.data_ptr(),
                2000,
                0,
                capacity,
                topk,
                miss.is_remote,
                ukv.is_valid,
                token_to_request,
                DSV32.page,
                plan_indices,
                plan_counts,
            )
            reservation.published = True

        fused_launch = FusedPublishLaunch(
            launch=publish,
            tensors=(
                acc.bitmap,
                acc.row_mask_acc,
                acc.selected_counts,
                acc.sync,
                offsets,
                page_ids,
                total,
                prefill_ids,
                token_to_request,
                plan_indices,
                plan_counts,
                masks,
                whole,
            ),
            scalars=("publish", DSV32.num_reqs, LAYER, 2, True, True),
            update=(
                fetch_seq,
                slot_base,
                capacity,
                page_ids.numel(),
                mask_slice.data_ptr(),
                whole_slice.data_ptr(),
                capacity,
            ),
            ext=ext,
            reservation=reservation,
        )
        prepared = SimpleNamespace(
            ticket=SimpleNamespace(
                session=session,
                supports_in_graph_wait=True,
                mark_ordered_in_graph=lambda: None,
            ),
            remote_indices=plan_indices.unsqueeze(1),
            remote_lens=plan_counts,
            staging_cache=staging_cache,
            consumed_event=None,
            fused_launch=fused_launch,
        )
        return sparse_mla_split._SplitFetch(
            context=None,
            provider=SimpleNamespace(
                wait_host=lambda prepared: None,
                release_after_current_stream=lambda prepared, **_: None,
            ),
            kv_cache=kv_cache,
            topk_indices=topk,
            block_table=block_table,
            page_block=DSV32.page,
            ukv=ukv,
            token_buffer_args=args,
            candidates=None,
            miss=miss,
            local_indices=glob,
            local_lens=lens,
            use_lengths=True,
            bg_copy_worker=None,
            prepared=prepared,
            async_pipeline=None,
            admission_plan=None,
            front=front,
            admission_submit=None,
        )

    def attend(q, cache, indices, lengths):
        rows = q.shape[0]
        width = (indices.view(rows, -1).clamp(min=0) % 7).sum(-1).float()
        width += lengths.float() + cache[0, 0, :64].float().sum()
        out = q[..., :512] * 0.5 + width.view(rows, 1, 1, 1).to(q.dtype)
        lse = q[:, 0, :, :1].float() + width.view(rows, 1, 1) * 1e-3
        return out, lse

    monkeypatch.setattr(decoder, "_attend", attend)
    heads, dim = 32, 576
    q_src = torch.empty(rows, heads, dim, dtype=torch.bfloat16, device="cuda")
    q = decoder.padded_q_target(rows, heads, dim, q_src.dtype, q_src.device)
    out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device="cuda")
    io = sparse_mla_split.SegmentIO(
        pre=lambda: torch.mul(q_src, 2, out=q),
        post=lambda result: torch.mul(result, 3, out=out),
        tensors=(q_src, out),
    )
    state = [tables.tags, tables.last, tables.score, tables.stats, kv]
    initial = [t.clone() for t in state]

    def run(graphed: bool, fetch_seq: int, slot_base: int):
        for t, init in zip(state, initial):
            t.copy_(init)
        out.zero_()
        control.zero_()
        request.zero_()
        decoder._segment_graphs.enabled = graphed
        result = decoder._finish(q, fetch_for(fetch_seq, slot_base), io)
        torch.accelerator.synchronize()
        assert int(control[0]) == 1 and int(control[2]) == 0
        header = request[:16].view(torch.int32).tolist()
        assert header[0] == fetch_seq and header[3] == slot_base
        return [
            t.clone()
            for t in (
                result,
                out,
                offsets,
                page_ids,
                total,
                plan_indices,
                plan_counts,
                masks,
                whole,
                request,
                *state,
            )
        ]

    first = run(False, 100, 0)
    room = STAGING_PAGES - int(first[4].item())
    assert room > 8
    for step, slot_base in enumerate((room, 5, room // 2, 0)):
        q_src.copy_(torch.randn_like(q_src, dtype=torch.float32) + step)
        want = run(False, 200 + step, slot_base)
        got = run(True, 200 + step, slot_base)
        for i, (gt, wt) in enumerate(zip(got, want)):
            assert torch.equal(gt, wt), f"step {step} output {i}"
    graphs = list(decoder._segment_graphs.graphs.values())
    assert len(graphs) == 1 and graphs[0] is not None
    assert not acc.bitmap.any() and not acc.row_mask_acc.any()


def test_dsv32_split_stats_count_fetched_pages_and_reuse(dsv32_decoder, monkeypatch):
    from vllm.v1.unified_kv import sparse_mla_split

    decoder, _ = dsv32_decoder
    monkeypatch.setattr(sparse_mla_split, "_SPLIT_STATS_EVERY", 3)
    s = Scenario(DSV32, 23, POLICY_LRU)
    detect = _gpu_detect(s, None)
    miss = SimpleNamespace(
        remote_pages=_cuda(detect["remote"]),
        is_remote=_cuda(detect["mask"].astype(bool)),
    )
    ukv = SimpleNamespace(
        token_request_ids=tuple(f"r{row}" for row in range(DSV32.num_reqs))
        + (None,) * (DSV32.num_rows - DSV32.num_reqs)
    )
    prepared = SimpleNamespace(remote_indices=_cuda(detect["remote"]))
    args = (_cuda(detect["global"]), prepared, torch.zeros(1), _cuda(s.topk), miss, ukv)
    for _ in range(2):
        decoder._log_split_stats(*args)
    window = decoder._stats_window
    remote = detect["mask"].astype(bool)
    rows, cols = np.nonzero(remote)
    pages = set(zip(rows.tolist(), detect["remote"][rows, cols].tolist()))
    assert window["pages"] == 2 * len(pages) and sum(window["hist"]) == window["pages"]
    # The second step repeats the first: every remote token was remote before.
    assert window["remote"] == 2 * remote.sum()
    assert window["reused"] == remote.sum()
    # The third call logs the window (with the buffer's counters) and resets.
    decoder._log_split_stats(*args)
    assert not decoder._stats_window


def test_dsv32_split_decoder_skips_the_buffer_below_the_minimum_batch(
    dsv32_decoder,
):
    decoder, buffer = dsv32_decoder
    ukv = SimpleNamespace(num_decodes=3, seq_lens=None)
    buffer.min_batch = 4
    assert decoder._token_buffer_args(ukv) is None
    buffer.min_batch = 3
    assert decoder._token_buffer_args(ukv) is not None
    decoder.layer_name = "model.layers.9.self_attn.attn"
    with pytest.raises(RuntimeError, match="no directory"):
        decoder._token_buffer_args(ukv)


def test_side_stream_fill_of_an_empty_batch_still_forks():
    s = Scenario(DSV4, 8, POLICY_LRU)
    gpu = _gpu_directory(s)
    kv, staging = _fill_buffers(DSV4, np.random.default_rng(10))
    empty = torch.empty((0, DSV4.width), dtype=torch.int32, device="cuda")
    args = list(
        _fill_args(
            s,
            gpu,
            empty,
            torch.empty((0, DSV4.width), dtype=torch.uint8, device="cuda"),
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
