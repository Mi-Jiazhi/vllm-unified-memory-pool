# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused split-decode miss chain against the four kernels it replaces.

``detect_mark`` (unified_kv_detect) + ``publish_and_map``
(unified_kv_peer_fetch) must reproduce detect -> mark -> publish -> map byte
for byte: the detect workspace, the plan (offsets, page ids, total, row masks,
whole-page flags), the staging token indices, the wire request block and the
control block. The fused accumulators must be clean after every round, since
every layer reuses them.
"""

import dataclasses
import itertools
import math

import numpy as np
import pytest
import torch

PAGE = 64
LAYER = 3
SLOT_WAIT_ITERS = 20_000_000
LOG2_DECAY = math.log2(0.7)
TOKBUF_SLOTS = 256
TOKBUF_LAYERS = 4
TOKBUF_LAYER = 2
# The four-kernel chain keeps its selected counts across calls, tagged by the
# fetch sequence, so every round needs a fresh one, as in production.
_FETCH_SEQS = itertools.count(40000)


@pytest.fixture(scope="module")
def ext():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    try:
        extension = unified_kv_mps_worker.load_extension()
    except RuntimeError as error:
        pytest.skip(str(error))
    if not hasattr(extension, "publish_and_map"):
        pytest.skip("peer-fetch extension predates publish_and_map")
    torch.accelerator.set_device_index(0)
    return extension


@pytest.fixture(scope="module")
def det():
    from vllm.v1.unified_kv.detect_kernel import detect_kernel_module

    module = detect_kernel_module()
    if module is None or not hasattr(module, "detect_mark"):
        pytest.skip("detect extension predates detect_mark")
    return module


@dataclasses.dataclass
class Step:
    topk: torch.Tensor
    block_table: torch.Tensor
    token_to_req: torch.Tensor
    token_to_request: torch.Tensor
    is_valid: torch.Tensor
    prefill_ids: torch.Tensor
    num_requests: int
    tokbuf: dict | None

    @property
    def page_stride(self) -> int:
        return -(-self.block_table.shape[1] // 32) * 32


def make_step(
    *,
    seed: int,
    num_requests: int,
    rows_per_request: int = 1,
    width: int = 2048,
    pages: int = 120,
    remote_frac: float = 0.045,
    padding: int = 0,
    tokbuf: bool = False,
) -> Step:
    """A decode step whose selected tokens are ``remote_frac`` remote.

    Request ordinals are a permutation of the batch rows, so a kernel that
    confused token_to_req with token_to_request would diverge.
    """
    rng = np.random.default_rng(seed)
    rows = num_requests * rows_per_request
    resident = rng.random((num_requests, pages)) < 0.5
    resident[:, 0] = True
    resident[:, 1] = False
    block_ids = rng.permutation(np.arange(500, 500 + num_requests * pages))
    block_table = np.full((num_requests, pages + 8), -1, np.int32)
    block_table[:, :pages] = np.where(
        resident, block_ids.reshape(num_requests, pages), -1
    )
    topk = np.full((rows + padding, width), -1, np.int32)
    for row in range(rows):
        req = row // rows_per_request
        res_tokens = np.flatnonzero(np.repeat(resident[req], PAGE))
        rem_tokens = np.flatnonzero(~np.repeat(resident[req], PAGE))
        count = width - int(rng.integers(0, 16))
        n_rem = min(int(round(count * remote_frac)), rem_tokens.size)
        n_res = min(count - n_rem, res_tokens.size)
        pick = np.concatenate(
            [
                rng.choice(rem_tokens, n_rem, replace=False),
                rng.choice(res_tokens, n_res, replace=False),
            ]
        )
        topk[row, : pick.size] = rng.permutation(pick)
    if padding:
        topk[rows:] = rng.integers(-1, pages * PAGE, (padding, width))
    perm = rng.permutation(num_requests).astype(np.int32)
    token_to_req = np.arange(rows, dtype=np.int32) // rows_per_request
    token_to_request = np.zeros(rows + padding, np.int32)
    token_to_request[:rows] = perm[token_to_req]
    is_valid = np.zeros(rows + padding, bool)
    is_valid[:rows] = True

    def cuda(array):
        return torch.from_numpy(np.ascontiguousarray(array)).cuda()

    tables = None
    if tokbuf:
        ids = num_requests + 2
        tags = np.full((ids, TOKBUF_LAYERS, TOKBUF_SLOTS), -1, np.int32)
        row_ids = np.full(num_requests, -1, np.int32)
        for req in range(num_requests):
            if req % 3 == 2:
                continue
            row_ids[req] = (req * 5) % ids
            selected = topk[req * rows_per_request]
            remote = [
                int(t) for t in selected if t >= 0 and block_table[req, t // PAGE] < 0
            ]
            held = remote[: len(remote) // 2][: TOKBUF_SLOTS // 2]
            slots = rng.choice(TOKBUF_SLOTS, len(held), replace=False)
            tags[row_ids[req], TOKBUF_LAYER, slots] = held
        tables = dict(
            tags=cuda(tags),
            last=cuda(rng.integers(0, 900, tags.shape).astype(np.int32)),
            score=cuda(rng.uniform(0.1, 4.0, tags.shape).astype(np.float32)),
            blocks=cuda(
                (np.arange(ids * TOKBUF_SLOTS // PAGE, dtype=np.int32) + 10).reshape(
                    ids, -1
                )
            ),
            row_ids=cuda(row_ids),
            seq_lens=cuda((1000 + 7 * np.arange(num_requests)).astype(np.int32)),
            stats=torch.zeros((TOKBUF_LAYERS, 8), dtype=torch.int64, device="cuda"),
        )
    return Step(
        topk=cuda(topk),
        block_table=cuda(block_table),
        token_to_req=cuda(token_to_req),
        token_to_request=cuda(token_to_request),
        is_valid=cuda(is_valid),
        prefill_ids=torch.arange(1000, 1000 + num_requests, dtype=torch.int64).cuda(),
        num_requests=num_requests,
        tokbuf=tables,
    )


def tokbuf_args(tables: dict) -> tuple:
    return (
        tables["tags"],
        tables["last"],
        tables["score"],
        tables["blocks"],
        tables["row_ids"],
        tables["seq_lens"],
        tables["stats"],
        TOKBUF_LAYER,
        0,
        LOG2_DECAY,
    )


def clone_tables(tables: dict | None) -> dict | None:
    return None if tables is None else {k: v.clone() for k, v in tables.items()}


@dataclasses.dataclass
class Wire:
    control: torch.Tensor
    request: torch.Tensor

    @classmethod
    def make(cls, ext, request_ready: int = 0) -> "Wire":
        control = torch.zeros(ext.control_bytes() // 4, dtype=torch.int32).cuda()
        control[0] = request_ready
        request = torch.zeros(ext.request_bytes(), dtype=torch.uint8).cuda()
        return cls(control, request)

    @property
    def ptrs(self) -> tuple[int, int]:
        return self.control.data_ptr(), self.request.data_ptr()


class Accumulators:
    """The fused chain's shared accumulators for one page stride."""

    def __init__(self, page_stride: int, max_requests: int = 256):
        i32 = dict(dtype=torch.int32, device="cuda")
        self.page_stride = page_stride
        self.bitmap = torch.zeros((max_requests, page_stride // 32), **i32)
        self.selected = torch.zeros((max_requests, page_stride // 32), **i32)
        self.row_mask_acc = torch.zeros(
            (max_requests, page_stride), dtype=torch.int64, device="cuda"
        )
        self.selected_counts = torch.zeros((max_requests, page_stride), **i32)
        self.sync = torch.zeros(1, **i32)

    def assert_clean(self) -> None:
        assert not self.bitmap.any(), "bitmap left dirty"
        assert not self.selected.any(), "selected bitmap left dirty"
        assert not self.row_mask_acc.any(), "row-mask accumulator left dirty"
        assert not self.selected_counts.any(), "selected counts left dirty"
        assert not self.sync.any(), "tickets left dirty"


@dataclasses.dataclass
class Outputs:
    workspace: tuple[torch.Tensor, ...]
    cand: torch.Tensor | None
    tables: dict | None
    offsets: torch.Tensor
    page_ids: torch.Tensor
    total: int
    masks: torch.Tensor | None
    whole: torch.Tensor | None
    indices: torch.Tensor
    counts: torch.Tensor


def _workspace(step: Step) -> tuple[torch.Tensor, ...]:
    rows, width = step.topk.shape
    i32 = dict(dtype=torch.int32, device="cuda")
    return (
        torch.full((rows, width), 77, **i32),
        torch.full((rows, width), 77, **i32),
        torch.full((rows, width), 77, **i32),
        torch.full((rows, width), 7, dtype=torch.uint8, device="cuda"),
        torch.full((rows, width), 77, **i32),
        torch.full((rows,), 77, **i32),
    )


@dataclasses.dataclass
class Plan:
    full_pages: int | None  # None: whole-page staging (no row masks)
    capacity: int = 4096
    slot_base: int = 7
    max_miss_pages: int = 0
    fetch_seq: int = dataclasses.field(default_factory=lambda: next(_FETCH_SEQS))


def _mask_buffers(plan: Plan):
    if plan.full_pages is None:
        return None, None, None, None
    total = plan.slot_base + plan.capacity + 16
    masks = torch.full((total,), 5, dtype=torch.int64, device="cuda")
    whole = torch.full((total,), 9, dtype=torch.uint8, device="cuda")
    end = plan.slot_base + plan.capacity
    return masks, whole, masks[plan.slot_base : end], whole[plan.slot_base : end]


def run_chain(det, ext, step: Step, plan: Plan, wire: Wire | None) -> Outputs:
    """detect -> mark -> publish -> map."""
    ws = _workspace(step)
    tables = clone_tables(step.tokbuf)
    cand = None
    detect_args = (
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        *ws,
        PAGE,
    )
    if tables is None:
        det.detect_compact_global(*detect_args)
    else:
        cand = torch.full_like(step.topk, 55)
        det.detect_compact_global_tokbuf(
            *detect_args, *tokbuf_args(tables), cand_out=cand
        )
    is_remote = ws[3].view(torch.bool)
    masks, whole, masks_view, whole_view = _mask_buffers(plan)
    kwargs = {}
    if masks is not None:
        kwargs.update(
            row_masks_out=masks_view,
            full_pages_per_request=plan.full_pages,
            whole_pages_out=whole_view,
        )
    if plan.max_miss_pages:
        kwargs["max_miss_pages"] = plan.max_miss_pages
    control_ptr, request_ptr = wire.ptrs if wire is not None else (0, 0)
    offsets, page_ids, total = ext.build_and_publish_plan(
        step.topk,
        is_remote,
        step.is_valid,
        step.token_to_request,
        step.prefill_ids,
        step.num_requests,
        PAGE,
        plan.fetch_seq,
        LAYER,
        control_ptr,
        request_ptr,
        SLOT_WAIT_ITERS if wire is None else wire_iters(wire),
        0,
        plan.slot_base,
        **kwargs,
    )
    indices = torch.full_like(step.topk, 33)
    counts = torch.full((step.topk.shape[0],), 33, dtype=torch.int32, device="cuda")
    ext.map_staging_token_indices_out(
        step.topk,
        is_remote,
        step.is_valid,
        step.token_to_request,
        offsets,
        page_ids,
        PAGE,
        control_ptr=control_ptr,
        staging_slot_base=plan.slot_base,
        staging_token_indices=indices,
        staging_token_counts=counts,
        **({} if masks is None else {"row_masks": masks_view}),
    )
    torch.accelerator.synchronize()
    total = int(total.item())
    return Outputs(
        ws,
        cand,
        tables,
        offsets.clone(),
        page_ids[:total].clone(),
        total,
        masks,
        whole,
        indices,
        counts,
    )


def wire_iters(wire: Wire) -> int:
    # An occupied slot is never freed in these tests: time out quickly.
    return 2000 if int(wire.control[0].item()) else SLOT_WAIT_ITERS


@dataclasses.dataclass
class Grouping:
    """The admission grouping publish_and_map writes (packed layout)."""

    counts: bool
    packed: torch.Tensor | None = None
    pages_cap: int = 0
    flag_len: int = 0


def run_fused(
    det,
    ext,
    step: Step,
    plan: Plan,
    wire: Wire | None,
    acc: Accumulators,
    grouping: Grouping | None = None,
) -> Outputs:
    """detect_mark -> publish_and_map."""
    ws = _workspace(step)
    tables = clone_tables(step.tokbuf)
    cand = None
    masks, whole, masks_view, whole_view = _mask_buffers(plan)
    with_masks = masks is not None
    counts_acc = (
        acc.selected_counts
        if (with_masks and plan.full_pages > 0)
        or (grouping is not None and grouping.counts)
        else None
    )
    control_ptr, request_ptr = wire.ptrs if wire is not None else (0, 0)
    rows = step.topk.shape[0]
    mark_args = (
        step.token_to_request,
        step.num_requests,
        acc.page_stride,
        acc.bitmap,
        acc.row_mask_acc if with_masks else None,
        counts_acc,
        control_ptr,
        rows != step.num_requests,
    )
    detect_args = (
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        *ws,
        PAGE,
    )
    selected = {} if grouping is None else {"selected": acc.selected}
    if tables is None:
        det.detect_mark(*detect_args, *mark_args, **selected)
    else:
        cand = torch.full_like(step.topk, 55)
        det.detect_mark_tokbuf(
            *detect_args, *tokbuf_args(tables), *mark_args, cand_out=cand, **selected
        )
    i32 = dict(dtype=torch.int32, device="cuda")
    packed = {}
    if grouping is not None:
        grouping.pages_cap = step.num_requests * step.topk.shape[1]
        grouping.flag_len = min(plan.capacity, grouping.pages_cap) if with_masks else 0
        words = 2 + 2 * (step.num_requests + 1) + 3 * grouping.pages_cap
        grouping.packed = torch.full((words + grouping.pages_cap // 4 + 1,), -7, **i32)
        packed = dict(
            selected=acc.selected,
            packed=grouping.packed,
            packed_pages_cap=grouping.pages_cap,
            packed_flag_len=grouping.flag_len,
            packed_counts=grouping.counts,
        )
    offsets = torch.full((step.num_requests + 1,), 99, **i32)
    page_ids = torch.full((262144,), 99, **i32)
    total = torch.full((1,), 99, **i32)
    indices = torch.full_like(step.topk, 33)
    counts = torch.full((rows,), 33, **i32)
    ext.publish_and_map(
        acc.bitmap,
        acc.row_mask_acc if with_masks else None,
        counts_acc,
        acc.sync,
        acc.page_stride,
        offsets,
        page_ids,
        total,
        masks_view,
        plan.full_pages if with_masks else 0,
        whole_view,
        step.prefill_ids,
        step.num_requests,
        plan.fetch_seq,
        LAYER,
        plan.slot_base,
        control_ptr,
        request_ptr,
        SLOT_WAIT_ITERS if wire is None else wire_iters(wire),
        0,
        plan.max_miss_pages,
        step.topk,
        ws[3].view(torch.bool),
        step.is_valid,
        step.token_to_request,
        PAGE,
        indices,
        counts,
        **packed,
    )
    torch.accelerator.synchronize()
    total = int(total.item())
    return Outputs(
        ws,
        cand,
        tables,
        offsets,
        page_ids[:total].clone(),
        total,
        masks,
        whole,
        indices,
        counts,
    )


def assert_same(a: Outputs, b: Outputs) -> None:
    names = ("page_ids", "local", "remote", "mask", "global", "lens")
    for name, x, y in zip(names, a.workspace, b.workspace):
        assert torch.equal(x, y), f"detect output {name} differs"
    if a.cand is not None:
        assert torch.equal(a.cand, b.cand), "detect cand_out differs"
    if a.tables is not None:
        for key in a.tables:
            assert torch.equal(a.tables[key], b.tables[key]), f"tables {key} differ"
    assert a.total == b.total, f"total {a.total} != {b.total}"
    assert torch.equal(a.offsets, b.offsets), "offsets differ"
    assert torch.equal(a.page_ids, b.page_ids), "page ids differ"
    if a.masks is not None:
        assert torch.equal(a.masks, b.masks), "row masks differ"
        assert torch.equal(a.whole, b.whole), "whole-page flags differ"
    assert torch.equal(a.counts, b.counts), "staging token counts differ"
    assert torch.equal(a.indices, b.indices), "staging token indices differ"


def assert_same_wire(a: Wire, b: Wire) -> None:
    assert torch.equal(a.control, b.control), (
        f"control {a.control[:4].tolist()} != {b.control[:4].tolist()}"
    )
    assert torch.equal(a.request, b.request), (
        "request block differs first at byte "
        f"{int((a.request != b.request).nonzero()[0])}"
    )


def compare(
    det,
    ext,
    step: Step,
    plan: Plan,
    *,
    wire: bool = True,
    request_ready: int = 0,
    acc: Accumulators | None = None,
):
    acc = acc or Accumulators(step.page_stride)
    wire_a = Wire.make(ext, request_ready) if wire else None
    wire_b = Wire.make(ext, request_ready) if wire else None
    old = run_chain(det, ext, step, plan, wire_a)
    new = run_fused(det, ext, step, plan, wire_b, acc)
    assert_same(old, new)
    if wire:
        assert_same_wire(wire_a, wire_b)
    acc.assert_clean()
    return old, wire_a


FULL_PAGES = [None, -1, 0, 2]


@pytest.mark.parametrize("num_requests", [1, 4, 16, 64])
@pytest.mark.parametrize("full_pages", FULL_PAGES)
def test_matches_chain_by_batch(det, ext, num_requests, full_pages):
    step = make_step(seed=num_requests, num_requests=num_requests)
    old, wire = compare(det, ext, step, Plan(full_pages))
    assert old.total > 0
    assert int(wire.control[0]) == 1, "the request was not published"


@pytest.mark.parametrize("remote_frac", [0.0, 0.045, 0.3, 1.0])
@pytest.mark.parametrize("full_pages", FULL_PAGES)
def test_matches_chain_by_miss_rate(det, ext, remote_frac, full_pages):
    step = make_step(seed=11, num_requests=8, remote_frac=remote_frac)
    compare(det, ext, step, Plan(full_pages))


@pytest.mark.parametrize("full_pages", FULL_PAGES)
@pytest.mark.parametrize("padding", [0, 3])
def test_multi_row_requests_and_padding(det, ext, full_pages, padding):
    """Two rows per request (flush_all) and FULL-decode padding rows."""
    step = make_step(
        seed=5,
        num_requests=6,
        rows_per_request=2,
        padding=padding,
        remote_frac=0.1,
    )
    compare(det, ext, step, Plan(full_pages))


@pytest.mark.parametrize("full_pages", FULL_PAGES)
def test_token_buffer_detect(det, ext, full_pages):
    step = make_step(seed=3, num_requests=10, remote_frac=0.15, tokbuf=True)
    old, _ = compare(det, ext, step, Plan(full_pages))
    hits = int(old.tables["stats"][TOKBUF_LAYER, 1])
    assert hits > 0, "the scenario never hit the token buffer"


@pytest.mark.parametrize("width", [256, 512])
def test_narrow_rows(det, ext, width):
    """Rows below detect's wide-block threshold take the 128-thread blocks."""
    step = make_step(
        seed=width, num_requests=200, width=width, pages=24, remote_frac=0.2
    )
    compare(det, ext, step, Plan(2))


def test_rounds_reuse_clean_accumulators(det, ext):
    acc = None
    for seed, full_pages in [(1, 2), (2, 2), (3, -1), (4, None), (5, 2)]:
        step = make_step(seed=seed, num_requests=12, remote_frac=0.2)
        acc = acc or Accumulators(step.page_stride)
        compare(det, ext, step, Plan(full_pages), acc=acc)


@pytest.mark.parametrize("full_pages", [None, 2])
def test_overflow_faults_and_leaves_accumulators_clean(det, ext, full_pages):
    step = make_step(seed=9, num_requests=6, remote_frac=0.3)
    reference = run_chain(det, ext, step, Plan(full_pages), None)
    plan = Plan(full_pages, max_miss_pages=reference.total - 1)
    assert plan.max_miss_pages > 0
    acc = Accumulators(step.page_stride)
    wire_a, wire_b = Wire.make(ext), Wire.make(ext)
    old = run_chain(det, ext, step, plan, wire_a)
    new = run_fused(det, ext, step, plan, wire_b, acc)
    assert old.total == 0 and not old.offsets.any()
    assert int(wire_a.control[2]) == 11, "expected UKV_FAULT_CAPACITY_OVERFLOW"
    assert_same(old, new)
    assert_same_wire(wire_a, wire_b)
    acc.assert_clean()
    # The four-kernel chain leaves its row-mask accumulator dirty on overflow;
    # rerunning the step unclipped once per ring set clears it for the tests
    # that use the chain as their reference.
    for _ in range(4):
        run_chain(det, ext, step, Plan(full_pages), None)


def test_occupied_slot_times_out_without_publishing(det, ext):
    step = make_step(seed=13, num_requests=5, remote_frac=0.1)
    old, wire = compare(det, ext, step, Plan(2), request_ready=1)
    assert int(wire.control[2]) == 9, "expected UKV_FAULT_DECODE_SLOT_TIMEOUT"
    assert old.total > 0


def test_capacity_past_the_mask_buffer_faults(det, ext):
    step = make_step(seed=17, num_requests=4, remote_frac=0.3)
    reference = run_chain(det, ext, step, Plan(2), None)
    compare(det, ext, step, Plan(2, capacity=reference.total - 3))


def test_page_past_the_stride_faults(det, ext):
    """A remote page beyond the accumulators' stride is a capacity fault."""
    step = make_step(seed=19, num_requests=2, pages=40, remote_frac=0.1)
    narrow = Accumulators(32)
    wire = Wire.make(ext)
    run_fused(det, ext, step, Plan(2), wire, narrow)
    assert int(wire.control[2]) == 11
    narrow.assert_clean()


def test_graph_replay_takes_each_rounds_publish_arguments(det, ext):
    """A captured detect_mark + publish_and_map replays the publish with the
    arguments update_fused_publish sets, as an eager launch with them would."""
    if not hasattr(ext, "update_fused_publish"):
        pytest.skip("peer-fetch extension predates update_fused_publish")
    step = make_step(seed=31, num_requests=8, remote_frac=0.1)
    rows = step.topk.shape[0]
    acc = Accumulators(step.page_stride)
    i32 = dict(dtype=torch.int32, device="cuda")
    ws = _workspace(step)
    masks = torch.zeros(8192, dtype=torch.int64, device="cuda")
    whole = torch.zeros(8192, dtype=torch.uint8, device="cuda")
    offsets = torch.zeros(step.num_requests + 1, **i32)
    page_ids = torch.zeros(4096, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.zeros_like(step.topk)
    counts = torch.zeros(rows, **i32)
    wire = Wire.make(ext)
    full_pages = 2

    def launch(plan: Plan) -> None:
        end = plan.slot_base + plan.capacity
        det.detect_mark(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws,
            PAGE,
            step.token_to_request,
            step.num_requests,
            acc.page_stride,
            acc.bitmap,
            acc.row_mask_acc,
            acc.selected_counts,
            wire.control.data_ptr(),
            False,
        )
        ext.publish_and_map(
            acc.bitmap,
            acc.row_mask_acc,
            acc.selected_counts,
            acc.sync,
            acc.page_stride,
            offsets,
            page_ids,
            total,
            masks[plan.slot_base : end],
            full_pages,
            whole[plan.slot_base : end],
            step.prefill_ids,
            step.num_requests,
            plan.fetch_seq,
            LAYER,
            plan.slot_base,
            *wire.ptrs,
            SLOT_WAIT_ITERS,
            0,
            plan.max_miss_pages,
            step.topk,
            ws[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            PAGE,
            indices,
            counts,
        )

    plans = [
        Plan(full_pages, slot_base=0, capacity=2048),
        Plan(full_pages, slot_base=3000, capacity=1500),
        Plan(full_pages, slot_base=17, capacity=4000, max_miss_pages=3900),
        Plan(full_pages, slot_base=5000, capacity=3000),
    ]
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.capture_begin()
        launch(plans[0])
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()
    node = ext.fused_publish_node(graph.raw_cuda_graph())
    assert node != 0
    for plan in plans[1:] + plans[:1]:
        end = plan.slot_base + plan.capacity
        wire.control.zero_()
        wire.request.zero_()
        masks.fill_(5)
        whole.fill_(9)
        ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            node,
            plan.fetch_seq,
            plan.slot_base,
            plan.max_miss_pages,
            page_ids.numel(),
            masks[plan.slot_base :].data_ptr(),
            whole[plan.slot_base :].data_ptr(),
            plan.capacity,
        )
        graph.replay()
        torch.accelerator.synchronize()
        reference_wire = Wire.make(ext)
        reference = run_fused(
            det, ext, step, plan, reference_wire, Accumulators(step.page_stride)
        )
        n = int(total.item())
        assert n == reference.total
        assert torch.equal(offsets, reference.offsets)
        assert torch.equal(page_ids[:n], reference.page_ids)
        assert torch.equal(
            masks[plan.slot_base : end], reference.masks[plan.slot_base : end]
        )
        assert torch.equal(
            whole[plan.slot_base : end], reference.whole[plan.slot_base : end]
        )
        assert torch.all(masks[: plan.slot_base] == 5)
        assert torch.equal(indices, reference.indices)
        assert torch.equal(counts, reference.counts)
        assert_same_wire(wire, reference_wire)
        acc.assert_clean()


def assert_grouping_matches(ext, step: Step, out: Outputs, grouping: Grouping):
    """The packed block equals the admission's device grouping of the same
    detect outputs (ukv_group_pages_packed_on_device_c's layout)."""
    r = step.num_requests
    cap = grouping.pages_cap
    packed = grouping.packed
    page_ids, remote_pages = out.workspace[0], out.workspace[2]
    if grouping.counts:
        sel_off, sel_pages, sel_counts, mis_off, mis_pages = (
            ext.group_pages_with_counts_on_device(
                page_ids, remote_pages, step.is_valid, step.token_to_request, r
            )
        )
    else:
        sel_off, sel_pages, mis_off, mis_pages = ext.group_pages_on_device(
            page_ids, remote_pages, step.is_valid, step.token_to_request, r
        )
    torch.accelerator.synchronize()
    assert packed[:2].tolist() == [0, 0], "overflow words"
    assert torch.equal(packed[2 : 3 + r], sel_off), "selected offsets differ"
    assert torch.equal(packed[3 + r : 4 + 2 * r], mis_off), "miss offsets differ"
    n_sel, n_mis = int(sel_off[-1]), int(mis_off[-1])
    base = 4 + 2 * r
    assert torch.equal(packed[base : base + n_sel], sel_pages[:n_sel]), (
        "selected pages differ"
    )
    mis = packed[base + cap : base + cap + n_mis]
    assert torch.equal(mis, mis_pages[:n_mis]), "miss pages differ"
    assert torch.equal(mis, out.page_ids), "miss pages differ from the plan"
    if grouping.counts:
        counts = packed[base + 2 * cap : base + 2 * cap + n_sel]
        assert torch.equal(counts, sel_counts[:n_sel]), "token counts differ"
    if grouping.flag_len:
        flags_at = (base + (3 if grouping.counts else 2) * cap) * 4
        flags = packed.view(torch.uint8)[flags_at : flags_at + out.total]
        slot_base = Plan(None).slot_base
        whole = out.whole[slot_base : slot_base + out.total]
        assert torch.equal(flags, whole), "whole-page flags differ"


@pytest.mark.parametrize("counts", [False, True])
@pytest.mark.parametrize("full_pages", FULL_PAGES)
@pytest.mark.parametrize(
    "shape",
    [
        dict(num_requests=1),
        dict(num_requests=16),
        dict(num_requests=64),
        dict(num_requests=6, rows_per_request=2, padding=3),
        dict(num_requests=10, tokbuf=True, remote_frac=0.15),
    ],
    ids=["bs1", "bs16", "bs64", "multirow", "tokbuf"],
)
def test_admission_grouping_matches(det, ext, counts, full_pages, shape):
    """publish_and_map's packed admission grouping equals the five-kernel
    grouping, and the fetch it publishes is still the chain's."""
    step = make_step(seed=41, **shape)
    plan = Plan(full_pages)
    acc = Accumulators(step.page_stride)
    wire_a, wire_b = Wire.make(ext), Wire.make(ext)
    old = run_chain(det, ext, step, plan, wire_a)
    grouping = Grouping(counts=counts)
    new = run_fused(det, ext, step, plan, wire_b, acc, grouping)
    assert_same(old, new)
    assert_same_wire(wire_a, wire_b)
    acc.assert_clean()
    assert_grouping_matches(ext, step, new, grouping)
