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


# ---------------------------------------------------------------------------
# Token-addressed staging (staging_rows_out, page=16, up to 16,384 pages, MTP)
# ---------------------------------------------------------------------------


def make_step_page(
    *,
    seed: int,
    page_block: int,
    num_requests: int,
    rows_per_request: int = 1,
    width: int = 2048,
    pages: int = 120,
    remote_frac: float = 0.045,
    padding: int = 0,
    tokbuf: bool = False,
) -> Step:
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
        res_tokens = np.flatnonzero(np.repeat(resident[req], page_block))
        rem_tokens = np.flatnonzero(~np.repeat(resident[req], page_block))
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
        topk[rows:] = rng.integers(-1, pages * page_block, (padding, width))
    token_to_req = np.arange(rows, dtype=np.int32) // rows_per_request
    token_to_request = np.zeros(rows + padding, np.int32)
    token_to_request[:rows] = token_to_req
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
                int(t)
                for t in selected
                if t >= 0 and block_table[req, t // page_block] < 0
            ]
            held = remote[: len(remote) // 2][: TOKBUF_SLOTS // 2]
            slots = rng.choice(TOKBUF_SLOTS, len(held), replace=False)
            tags[row_ids[req], TOKBUF_LAYER, slots] = held
        tables = dict(
            tags=cuda(tags),
            last=cuda(rng.integers(0, 900, tags.shape).astype(np.int32)),
            score=cuda(rng.uniform(0.1, 4.0, tags.shape).astype(np.float32)),
            blocks=cuda(
                (
                    np.arange(ids * TOKBUF_SLOTS // page_block, dtype=np.int32) + 10
                ).reshape(ids, -1)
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


@pytest.mark.parametrize("counts", [False, True])
@pytest.mark.parametrize("full_pages", [-1, 0, 2, 4])
@pytest.mark.parametrize(
    "shape",
    [
        dict(num_requests=1, pages=300),
        dict(num_requests=8, rows_per_request=3, pages=2048, tokbuf=True),
        dict(num_requests=4, rows_per_request=3, pages=12672, remote_frac=0.2),
        dict(num_requests=6, rows_per_request=3, pages=512, padding=3),
    ],
    ids=["bs1", "mtp_bs8_tokbuf", "mtp_16k_pages", "mtp_padded"],
)
def test_publish_token_rows_and_map_matches_unfused_and_packs_grouping(
    det, ext, counts, full_pages, shape
):
    """Token-addressed detect_mark + publish_and_map (2-kernel fused path)
    matches the 4-kernel unfused chain byte-for-byte across wire, staging_rows,
    staging_token_indices, and packed admission grouping (up to 16K pages, s_q=3).
    """
    page_block = 16
    step = make_step_page(seed=107, page_block=page_block, **shape)
    rows = step.topk.shape[0]
    slot_base = 12
    capacity = 8192
    max_staging_rows = capacity * page_block
    fetch_seq = next(_FETCH_SEQS)

    # 1. Unfused 4-kernel reference chain
    ws_ref = _workspace(step)
    tables_ref = clone_tables(step.tokbuf)
    cand_ref = None
    detect_args_ref = (
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        *ws_ref,
        page_block,
    )
    if tables_ref is None:
        det.detect_compact_global(*detect_args_ref)
    else:
        cand_ref = torch.full_like(step.topk, 55)
        det.detect_compact_global_tokbuf(
            *detect_args_ref, *tokbuf_args(tables_ref), cand_out=cand_ref
        )
    is_remote_ref = ws_ref[3].view(torch.bool)
    masks_ref = torch.zeros(capacity, dtype=torch.int64, device="cuda")
    whole_ref = torch.zeros(capacity, dtype=torch.uint8, device="cuda")
    srows_ref = torch.zeros(capacity, dtype=torch.int32, device="cuda")
    wire_ref = Wire.make(ext)
    offsets_ref, page_ids_ref, total_ref = ext.build_and_publish_plan(
        step.topk,
        is_remote_ref,
        step.is_valid,
        step.token_to_request,
        step.prefill_ids,
        step.num_requests,
        page_block,
        fetch_seq,
        LAYER,
        *wire_ref.ptrs,
        SLOT_WAIT_ITERS,
        0,
        slot_base,
        row_masks_out=masks_ref,
        full_pages_per_request=full_pages,
        whole_pages_out=whole_ref,
        staging_rows_out=srows_ref,
        max_staging_rows=max_staging_rows,
        max_miss_pages=capacity,
    )
    indices_ref = torch.full_like(step.topk, 33)
    counts_ref = torch.full((rows,), 33, dtype=torch.int32, device="cuda")
    ext.map_staging_token_indices_out(
        step.topk,
        is_remote_ref,
        step.is_valid,
        step.token_to_request,
        offsets_ref,
        page_ids_ref,
        page_block,
        control_ptr=wire_ref.control.data_ptr(),
        staging_slot_base=slot_base,
        staging_token_indices=indices_ref,
        staging_token_counts=counts_ref,
        row_masks=masks_ref,
        staging_rows=srows_ref,
    )
    torch.accelerator.synchronize()
    n_ref = int(total_ref.item())

    # 2. Fused token-addressed detect_mark + publish_and_map + grouping
    acc = Accumulators(step.page_stride)
    ws_fus = _workspace(step)
    tables_fus = clone_tables(step.tokbuf)
    cand_fus = None
    wire_fus = Wire.make(ext)
    counts_acc = acc.selected_counts if (full_pages > 0 or counts) else None
    mark_args = (
        step.token_to_request,
        step.num_requests,
        acc.page_stride,
        acc.bitmap,
        acc.row_mask_acc,
        counts_acc,
        wire_fus.control.data_ptr(),
        rows != step.num_requests,
    )
    detect_args_fus = (
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        *ws_fus,
        page_block,
    )
    if tables_fus is None:
        det.detect_mark(*detect_args_fus, *mark_args, selected=acc.selected)
    else:
        cand_fus = torch.full_like(step.topk, 55)
        det.detect_mark_tokbuf(
            *detect_args_fus,
            *tokbuf_args(tables_fus),
            *mark_args,
            cand_out=cand_fus,
            selected=acc.selected,
        )
    i32 = dict(dtype=torch.int32, device="cuda")
    pages_cap = min(262144, step.topk.numel())
    flag_len = min(capacity, pages_cap)
    words = 2 + 2 * (step.num_requests + 1) + (3 if counts else 2) * pages_cap
    packed = torch.full((words + (flag_len + 3) // 4 + 4,), -7, **i32)

    masks_fus = torch.zeros(capacity, dtype=torch.int64, device="cuda")
    whole_fus = torch.zeros(capacity, dtype=torch.uint8, device="cuda")
    srows_fus = torch.zeros(capacity, dtype=torch.int32, device="cuda")
    offsets_fus = torch.full((step.num_requests + 1,), 99, **i32)
    page_ids_fus = torch.full((262144,), 99, **i32)
    total_fus = torch.full((1,), 99, **i32)
    indices_fus = torch.full_like(step.topk, 33)
    counts_fus = torch.full((rows,), 33, **i32)

    ext.publish_and_map(
        acc.bitmap,
        acc.row_mask_acc,
        counts_acc,
        acc.sync,
        acc.page_stride,
        offsets_fus,
        page_ids_fus,
        total_fus,
        masks_fus,
        full_pages,
        whole_fus,
        step.prefill_ids,
        step.num_requests,
        fetch_seq,
        LAYER,
        slot_base,
        *wire_fus.ptrs,
        SLOT_WAIT_ITERS,
        0,
        capacity,
        step.topk,
        ws_fus[3].view(torch.bool),
        step.is_valid,
        step.token_to_request,
        page_block,
        indices_fus,
        counts_fus,
        selected=acc.selected,
        packed=packed,
        packed_pages_cap=pages_cap,
        packed_flag_len=flag_len,
        packed_counts=counts,
        staging_rows_out=srows_fus,
        max_staging_rows=max_staging_rows,
    )
    torch.accelerator.synchronize()
    n_fus = int(total_fus.item())

    assert n_fus == n_ref
    assert torch.equal(offsets_fus, offsets_ref)
    assert torch.equal(page_ids_fus[:n_fus], page_ids_ref[:n_ref])
    assert torch.equal(masks_fus[:n_fus], masks_ref[:n_ref])
    assert torch.equal(whole_fus[:n_fus], whole_ref[:n_ref])
    assert torch.equal(srows_fus[:n_fus], srows_ref[:n_ref])
    assert torch.equal(indices_fus, indices_ref)
    assert torch.equal(counts_fus, counts_ref)
    assert_same_wire(wire_ref, wire_fus)
    acc.assert_clean()

    # Check packed admission grouping against 3-kernel device reference
    grouping = Grouping(
        counts=counts, packed=packed, pages_cap=pages_cap, flag_len=flag_len
    )
    whole_padded = torch.zeros(slot_base + capacity, dtype=torch.uint8, device="cuda")
    whole_padded[slot_base : slot_base + capacity] = whole_fus
    out_fus = Outputs(
        ws_fus,
        cand_fus,
        tables_fus,
        offsets_fus,
        page_ids_fus[:n_fus].clone(),
        n_fus,
        masks_fus,
        whole_padded,
        indices_fus,
        counts_fus,
    )
    # Use Plan(None).slot_base == 7 slice alignment for assert_grouping_matches
    whole_for_assert = torch.zeros(7 + capacity, dtype=torch.uint8, device="cuda")
    whole_for_assert[7 : 7 + capacity] = whole_fus
    out_fus.whole = whole_for_assert
    assert_grouping_matches(ext, step, out_fus, grouping)


def test_token_rows_graph_replay_updates_both_nodes(det, ext):
    """Captured detect_mark + token-addressed publish_and_map updates both
    kernel nodes (publish_and_group_token_rows + map_staging_token_indices_row)
    across partitions and fetch sequences."""
    page_block = 16
    step = make_step_page(
        seed=211,
        page_block=page_block,
        num_requests=8,
        rows_per_request=3,
        pages=1024,
        remote_frac=0.15,
    )
    rows = step.topk.shape[0]
    acc = Accumulators(step.page_stride)
    i32 = dict(dtype=torch.int32, device="cuda")
    ws = _workspace(step)
    masks_arena = torch.zeros(16384, dtype=torch.int64, device="cuda")
    whole_arena = torch.zeros(16384, dtype=torch.uint8, device="cuda")
    srows_arena = torch.zeros(16384, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(step.num_requests + 1, **i32)
    page_ids = torch.zeros(16384, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.zeros_like(step.topk)
    counts = torch.zeros(rows, **i32)
    pages_cap = min(262144, step.topk.numel())
    packed = torch.zeros(2 + 2 * (step.num_requests + 1) + 3 * pages_cap + 1024, **i32)
    wire = Wire.make(ext)
    full_pages = 4

    def launch(slot_base: int, part_base: int, part_pages: int, fseq: int) -> None:
        det.detect_mark(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws,
            page_block,
            step.token_to_request,
            step.num_requests,
            acc.page_stride,
            acc.bitmap,
            acc.row_mask_acc,
            acc.selected_counts,
            wire.control.data_ptr(),
            True,
            selected=acc.selected,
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
            masks_arena[part_base : part_base + part_pages],
            full_pages,
            whole_arena[part_base : part_base + part_pages],
            step.prefill_ids,
            step.num_requests,
            fseq,
            LAYER,
            slot_base,
            *wire.ptrs,
            SLOT_WAIT_ITERS,
            0,
            part_pages,
            step.topk,
            ws[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            page_block,
            indices,
            counts,
            selected=acc.selected,
            packed=packed,
            packed_pages_cap=pages_cap,
            packed_flag_len=part_pages,
            packed_counts=True,
            staging_rows_out=srows_arena[part_base : part_base + part_pages],
            max_staging_rows=2048 * page_block,
        )

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.capture_begin()
        launch(slot_base=0, part_base=0, part_pages=4096, fseq=50001)
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()

    pub_node = ext.fused_publish_node(graph.raw_cuda_graph())
    map_node = ext.fused_map_node(graph.raw_cuda_graph())
    assert pub_node != 0 and map_node != 0

    for slot_base, part_base, part_pages, fseq in [
        (392, 4096, 4096, 50002),
        (784, 8192, 4096, 50003),
        (0, 0, 4096, 50004),
    ]:
        wire.control.zero_()
        wire.request.zero_()
        ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            pub_node,
            fseq,
            slot_base,
            part_pages,
            page_ids.numel(),
            masks_arena[part_base:].data_ptr(),
            whole_arena[part_base:].data_ptr(),
            part_pages,
            part_pages,
            map_node,
            srows_arena[part_base:].data_ptr(),
            2048 * page_block,
        )
        graph.replay()
        torch.accelerator.synchronize()
        acc.assert_clean()

        # Eager reference with the same partition & slot_base
        ref_wire = Wire.make(ext)
        ref_masks = torch.zeros(part_pages, dtype=torch.int64, device="cuda")
        ref_whole = torch.zeros(part_pages, dtype=torch.uint8, device="cuda")
        ref_srows = torch.zeros(part_pages, dtype=torch.int32, device="cuda")
        ref_offsets, ref_pages, ref_total = ext.build_and_publish_plan(
            step.topk,
            ws[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            step.prefill_ids,
            step.num_requests,
            page_block,
            fseq,
            LAYER,
            *ref_wire.ptrs,
            SLOT_WAIT_ITERS,
            0,
            slot_base,
            row_masks_out=ref_masks,
            full_pages_per_request=full_pages,
            whole_pages_out=ref_whole,
            staging_rows_out=ref_srows,
            max_staging_rows=2048 * page_block,
            max_miss_pages=part_pages,
        )
        ref_indices, ref_counts = ext.map_staging_token_indices(
            step.topk,
            ws[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            ref_offsets,
            ref_pages,
            page_block,
            control_ptr=ref_wire.control.data_ptr(),
            staging_slot_base=slot_base,
            row_masks=ref_masks,
            staging_rows=ref_srows,
        )
        torch.accelerator.synchronize()
        n = int(total.item())
        assert n == int(ref_total.item())
        assert torch.equal(offsets, ref_offsets)
        assert torch.equal(page_ids[:n], ref_pages[:n])
        assert torch.equal(srows_arena[part_base : part_base + n], ref_srows[:n])
        assert torch.equal(indices, ref_indices)
        assert torch.equal(counts, ref_counts)
        assert_same_wire(wire, ref_wire)


@pytest.mark.parametrize("num_requests", [1, 12, 16])
@pytest.mark.parametrize("active_words", [0, 36])
def test_token_rows_coop_pdl_and_skip_pages_bit_exact(
    det, ext, num_requests, active_words
):
    """Cooperative fused publish + PDL map + active_words + optional page_out
    skip reproduces the unfused chain bit-for-bit across repeated CUDA graph
    replays with changing partition pointers and fetch sequences."""
    page_block = 16
    # Use a wide page_stride (4096 pages = 128 words) with active tokens inside
    # the first 1024 pages (32 words) so active_words=36 trims >70% of the tail.
    step = make_step_page(
        seed=307 + num_requests,
        page_block=page_block,
        num_requests=num_requests,
        rows_per_request=1,
        pages=1024,
        remote_frac=0.35,
        tokbuf=True,
    )
    # Pad block_table width to 4096 pages while tokens stay in [0, 1024*16).
    wide_bt = torch.full((num_requests, 4096), -1, dtype=torch.int32, device="cuda")
    wide_bt[:, : step.block_table.shape[1]] = step.block_table
    step.block_table = wide_bt

    rows = step.topk.shape[0]
    acc = Accumulators(step.page_stride)
    i32 = dict(dtype=torch.int32, device="cuda")
    ws_ref = _workspace(step)
    ws_opt = _workspace(step)
    tables_ref = clone_tables(step.tokbuf)
    tables_opt = clone_tables(step.tokbuf)
    assert tables_ref is not None and tables_opt is not None

    masks_arena = torch.zeros(32768, dtype=torch.int64, device="cuda")
    whole_arena = torch.zeros(32768, dtype=torch.uint8, device="cuda")
    srows_arena = torch.zeros(32768, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(num_requests + 1, **i32)
    page_ids = torch.zeros(32768, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.zeros_like(step.topk)
    counts = torch.zeros(rows, **i32)
    wire = Wire.make(ext)

    # First run reference detect_compact_global_tokbuf to verify detect_mark
    # with page_out=local_out=remote_out=None matches mask_out/global_out/lens.
    det.detect_compact_global_tokbuf(
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        *ws_ref,
        page_block,
        *tokbuf_args(tables_ref),
    )

    def launch_opt(slot_base: int, part_base: int, part_pages: int, fseq: int):
        det.detect_mark_tokbuf(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            None,
            None,
            None,
            ws_opt[3],
            ws_opt[4],
            ws_opt[5],
            page_block,
            *tokbuf_args(tables_opt),
            step.token_to_request,
            step.num_requests,
            acc.page_stride,
            acc.bitmap,
            acc.row_mask_acc,
            None,
            wire.control.data_ptr(),
            False,
            None,
            None,
        )
        ext.publish_and_map(
            acc.bitmap,
            acc.row_mask_acc,
            None,
            acc.sync,
            acc.page_stride,
            offsets,
            page_ids,
            total,
            masks_arena[part_base : part_base + part_pages],
            0,
            whole_arena[part_base : part_base + part_pages],
            step.prefill_ids,
            step.num_requests,
            fseq,
            LAYER,
            slot_base,
            *wire.ptrs,
            SLOT_WAIT_ITERS,
            0,
            part_pages,
            step.topk,
            ws_opt[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            page_block,
            indices,
            counts,
            staging_rows_out=srows_arena[part_base : part_base + part_pages],
            max_staging_rows=4096 * page_block,
            active_words=active_words,
        )

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.capture_begin()
        launch_opt(slot_base=0, part_base=0, part_pages=16384, fseq=60001)
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()

    pub_node = ext.fused_publish_node(graph.raw_cuda_graph())
    map_node = ext.fused_map_node(graph.raw_cuda_graph())
    assert pub_node != 0 and map_node != 0

    for slot_base, part_base, part_pages, fseq in [
        (0, 0, 16384, 60002),
        (512, 16384, 16384, 60003),
        (128, 0, 16384, 60004),
    ]:
        wire.control.zero_()
        wire.request.zero_()
        ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            pub_node,
            fseq,
            slot_base,
            part_pages,
            page_ids.numel(),
            masks_arena[part_base:].data_ptr(),
            whole_arena[part_base:].data_ptr(),
            part_pages,
            0,
            map_node,
            srows_arena[part_base:].data_ptr(),
            4096 * page_block,
            [],
            active_words,
        )
        graph.replay()
        torch.accelerator.synchronize()
        acc.assert_clean()

        # Verify detect outputs match reference (mask, global_out, lens).
        assert torch.equal(ws_opt[3], ws_ref[3])
        assert torch.equal(ws_opt[4], ws_ref[4])
        assert torch.equal(ws_opt[5], ws_ref[5])

        ref_wire = Wire.make(ext)
        ref_masks = torch.zeros(part_pages, dtype=torch.int64, device="cuda")
        ref_whole = torch.zeros(part_pages, dtype=torch.uint8, device="cuda")
        ref_srows = torch.zeros(part_pages, dtype=torch.int32, device="cuda")
        ref_offsets, ref_pages, ref_total = ext.build_and_publish_plan(
            step.topk,
            ws_ref[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            step.prefill_ids,
            step.num_requests,
            page_block,
            fseq,
            LAYER,
            *ref_wire.ptrs,
            SLOT_WAIT_ITERS,
            0,
            slot_base,
            row_masks_out=ref_masks,
            full_pages_per_request=0,
            whole_pages_out=ref_whole,
            staging_rows_out=ref_srows,
            max_staging_rows=4096 * page_block,
            max_miss_pages=part_pages,
        )
        ref_indices, ref_counts = ext.map_staging_token_indices(
            step.topk,
            ws_ref[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            ref_offsets,
            ref_pages,
            page_block,
            control_ptr=ref_wire.control.data_ptr(),
            staging_slot_base=slot_base,
            row_masks=ref_masks,
            staging_rows=ref_srows,
        )
        torch.accelerator.synchronize()
        n = int(total.item())
        assert n == int(ref_total.item())
        assert torch.equal(offsets, ref_offsets)
        assert torch.equal(page_ids[:n], ref_pages[:n])
        assert torch.equal(masks_arena[part_base : part_base + n], ref_masks[:n])
        assert torch.equal(whole_arena[part_base : part_base + n], ref_whole[:n])
        assert torch.equal(srows_arena[part_base : part_base + n], ref_srows[:n])
        assert torch.equal(indices, ref_indices)
        assert torch.equal(counts, ref_counts)
        assert_same_wire(wire, ref_wire)


@pytest.mark.parametrize("num_requests", [1, 8, 12, 16])
@pytest.mark.parametrize("use_tokbuf", [False, True])
@pytest.mark.parametrize("num_producers", [1, 4])
def test_single_kernel_detect_publish_map_graph_replay_bit_exact(
    det, ext, num_requests, use_tokbuf, num_producers
):
    """Single-kernel cooperative ukv_detect_publish_map_p16_kernel reproduces
    detect_mark + publish_and_map bit-for-bit across repeated CUDA graph
    replays with changing partition pointers, fetch sequences, and multi-
    producer fan-out."""
    if not hasattr(ext, "detect_publish_map"):
        pytest.skip("peer-fetch extension predates detect_publish_map")
    page_block = 16
    step = make_step_page(
        seed=503 + num_requests + (100 if use_tokbuf else 0) + num_producers,
        page_block=page_block,
        num_requests=num_requests,
        rows_per_request=1,
        pages=1024,
        remote_frac=0.45,
        tokbuf=use_tokbuf,
    )
    if use_tokbuf and step.tokbuf is not None:
        # make_step_page uses (req * 5) % (num_requests + 2), which collides
        # when gcd(5, num_requests + 2) == 5 (e.g. num_requests=8 -> ids=10),
        # putting two requests' tags into one buffer with potential duplicates.
        # Assign unique buffer ids per request (production invariant).
        unique_ids = torch.arange(num_requests, dtype=torch.int32, device="cuda")
        new_tags = torch.full_like(step.tokbuf["tags"], -1)
        for r in range(num_requests):
            old_bid = int(step.tokbuf["row_ids"][r].item())
            if old_bid >= 0:
                vals = step.tokbuf["tags"][old_bid, TOKBUF_LAYER]
                uniq = torch.unique(vals[vals >= 0])
                new_tags[r, TOKBUF_LAYER, : uniq.numel()] = uniq
            else:
                unique_ids[r] = -1
        step.tokbuf["tags"] = new_tags
        step.tokbuf["row_ids"] = unique_ids
    # DPM requires 1:1 ordinal mapping (row == request ordinal).
    step.token_to_request = torch.arange(num_requests, dtype=torch.int32, device="cuda")
    wide_bt = torch.full((num_requests, 4096), -1, dtype=torch.int32, device="cuda")
    wide_bt[:, : step.block_table.shape[1]] = step.block_table
    step.block_table = wide_bt
    active_pages = 2048

    rows = step.topk.shape[0]
    i32 = dict(dtype=torch.int32, device="cuda")
    ws_ref = _workspace(step)
    ws_dpm = _workspace(step)
    tables_ref = clone_tables(step.tokbuf) if use_tokbuf else None
    tables_dpm = clone_tables(step.tokbuf) if use_tokbuf else None
    cand_ref = torch.zeros_like(step.topk) if use_tokbuf else None
    cand_dpm = torch.zeros_like(step.topk) if use_tokbuf else None

    masks_arena = torch.zeros(32768, dtype=torch.int64, device="cuda")
    whole_arena = torch.zeros(32768, dtype=torch.uint8, device="cuda")
    srows_arena = torch.zeros(32768, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(num_requests + 1, **i32)
    page_ids = torch.zeros(32768, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.zeros_like(step.topk)
    counts = torch.zeros(rows, **i32)

    wires = [Wire.make(ext) for _ in range(num_producers)]
    prod_slots = (
        torch.tensor([i % num_producers for i in range(num_requests)], **i32)
        if num_producers > 1
        else None
    )

    if use_tokbuf:
        assert tables_ref is not None
        det.detect_compact_global_tokbuf(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws_ref,
            page_block,
            *tokbuf_args(tables_ref),
            cand_out=cand_ref,
        )
    else:
        det.detect_compact_global(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws_ref,
            page_block,
        )

    def launch_dpm(slot_base: int, part_base: int, part_pages: int, fseqs: list[int]):
        tb_kw = {}
        if use_tokbuf:
            assert tables_dpm is not None
            tb_t = tokbuf_args(tables_dpm)
            tb_kw = dict(
                cand_out=cand_dpm,
                tb_tags=tb_t[0],
                tb_last=tb_t[1],
                tb_score=tb_t[2],
                tb_blocks=tb_t[3],
                tb_row_ids=tb_t[4],
                tb_seq_lens=tb_t[5],
                tb_stats=tb_t[6],
                tb_layer=tb_t[7],
                tb_policy=tb_t[8],
                tb_log2_decay=tb_t[9],
            )
        mp_kw = {}
        if num_producers > 1:
            mp_kw = dict(
                req_producer_slots=prod_slots,
                multi_control_ptrs=[w.ptrs[0] for w in wires],
                multi_request_ptrs=[w.ptrs[1] for w in wires],
                multi_fetch_seqs=fseqs,
            )
        ext.detect_publish_map(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            ws_dpm[3],
            ws_dpm[4],
            ws_dpm[5],
            page_block,
            step.page_stride,
            active_pages,
            offsets,
            page_ids,
            total,
            masks_arena[part_base : part_base + part_pages],
            0,
            whole_arena[part_base : part_base + part_pages],
            srows_arena[part_base : part_base + part_pages],
            4096 * page_block,
            step.prefill_ids,
            step.num_requests,
            fseqs[0],
            LAYER,
            slot_base,
            wires[0].ptrs[0],
            wires[0].ptrs[1],
            SLOT_WAIT_ITERS,
            0,
            part_pages,
            indices,
            counts,
            **tb_kw,
            **mp_kw,
        )

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.capture_begin()
        launch_dpm(
            slot_base=0,
            part_base=0,
            part_pages=16384,
            fseqs=[70001 + p for p in range(num_producers)],
        )
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()

    pub_node = ext.fused_publish_node(graph.raw_cuda_graph())
    map_node = ext.fused_map_node(graph.raw_cuda_graph())
    assert pub_node != 0 and map_node == 0

    acc_ref = Accumulators(step.page_stride)
    for rnd, (slot_base, part_base, part_pages) in enumerate(
        [(0, 0, 16384), (256, 16384, 16384), (64, 0, 16384)]
    ):
        fseqs = [71000 + rnd * 10 + p for p in range(num_producers)]
        for w in wires:
            w.control.zero_()
            w.request.zero_()
        if use_tokbuf and tables_dpm is not None:
            assert step.tokbuf is not None
            tables_dpm["last"].copy_(step.tokbuf["last"])
            tables_dpm["score"].copy_(step.tokbuf["score"])
            tables_dpm["stats"].zero_()
        ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            pub_node,
            fseqs[0],
            slot_base,
            part_pages,
            page_ids.numel(),
            masks_arena[part_base:].data_ptr(),
            whole_arena[part_base:].data_ptr(),
            part_pages,
            0,
            0,
            srows_arena[part_base:].data_ptr(),
            4096 * page_block,
            fseqs if num_producers > 1 else [],
            0,
        )
        graph.replay()
        torch.accelerator.synchronize()

        assert torch.equal(ws_dpm[3], ws_ref[3])
        assert torch.equal(ws_dpm[4], ws_ref[4])
        assert torch.equal(ws_dpm[5], ws_ref[5])
        if use_tokbuf:
            assert cand_dpm is not None and cand_ref is not None
            assert tables_dpm is not None and tables_ref is not None
            assert torch.equal(cand_dpm, cand_ref)
            assert torch.equal(tables_dpm["last"], tables_ref["last"])
            assert torch.equal(tables_dpm["score"], tables_ref["score"])
            assert torch.equal(tables_dpm["stats"], tables_ref["stats"])

        ref_wires = [Wire.make(ext) for _ in range(num_producers)]
        ref_offsets = torch.zeros(num_requests + 1, **i32)
        ref_pages = torch.zeros(32768, **i32)
        ref_total = torch.zeros(1, **i32)
        ref_masks = torch.zeros(part_pages, dtype=torch.int64, device="cuda")
        ref_whole = torch.zeros(part_pages, dtype=torch.uint8, device="cuda")
        ref_srows = torch.zeros(part_pages, dtype=torch.int32, device="cuda")
        ref_indices = torch.zeros_like(step.topk)
        ref_counts = torch.zeros(rows, **i32)
        ws_tmp = _workspace(step)
        tables_tmp = clone_tables(step.tokbuf) if use_tokbuf else None
        if use_tokbuf:
            assert tables_tmp is not None
            det.detect_mark_tokbuf(
                step.topk,
                step.block_table,
                step.token_to_req,
                step.is_valid,
                None,
                None,
                None,
                ws_tmp[3],
                ws_tmp[4],
                ws_tmp[5],
                page_block,
                *tokbuf_args(tables_tmp),
                step.token_to_request,
                step.num_requests,
                acc_ref.page_stride,
                acc_ref.bitmap,
                acc_ref.row_mask_acc,
                None,
                ref_wires[0].ptrs[0],
                False,
                None,
                None,
            )
        else:
            det.detect_mark(
                step.topk,
                step.block_table,
                step.token_to_req,
                step.is_valid,
                None,
                None,
                None,
                ws_tmp[3],
                ws_tmp[4],
                ws_tmp[5],
                page_block,
                step.token_to_request,
                step.num_requests,
                acc_ref.page_stride,
                acc_ref.bitmap,
                acc_ref.row_mask_acc,
                None,
                ref_wires[0].ptrs[0],
                False,
                None,
            )
        mp_ref_kw = {}
        if num_producers > 1:
            mp_ref_kw = dict(
                req_producer_slots=prod_slots,
                multi_control_ptrs=[w.ptrs[0] for w in ref_wires],
                multi_request_ptrs=[w.ptrs[1] for w in ref_wires],
                multi_fetch_seqs=fseqs,
            )
        ext.publish_and_map(
            acc_ref.bitmap,
            acc_ref.row_mask_acc,
            None,
            acc_ref.sync,
            acc_ref.page_stride,
            ref_offsets,
            ref_pages,
            ref_total,
            ref_masks,
            0,
            ref_whole,
            step.prefill_ids,
            step.num_requests,
            fseqs[0],
            LAYER,
            slot_base,
            *ref_wires[0].ptrs,
            SLOT_WAIT_ITERS,
            0,
            part_pages,
            step.topk,
            ws_tmp[3].view(torch.bool),
            step.is_valid,
            step.token_to_request,
            page_block,
            ref_indices,
            ref_counts,
            staging_rows_out=ref_srows,
            max_staging_rows=4096 * page_block,
            **mp_ref_kw,
        )
        torch.accelerator.synchronize()
        acc_ref.assert_clean()

        n = int(total.item())
        assert n == int(ref_total.item())
        assert torch.equal(offsets, ref_offsets)
        assert torch.equal(page_ids[:n], ref_pages[:n])
        assert torch.equal(masks_arena[part_base : part_base + n], ref_masks[:n])
        assert torch.equal(whole_arena[part_base : part_base + n], ref_whole[:n])
        assert torch.equal(srows_arena[part_base : part_base + n], ref_srows[:n])
        assert torch.equal(indices, ref_indices)
        assert torch.equal(counts, ref_counts)
        for p in range(num_producers):
            assert_same_wire(wires[p], ref_wires[p])


@pytest.mark.parametrize("num_producers", [1, 4])
@pytest.mark.parametrize("tokbuf", [False, True])
def test_dpm_batch_updater_multilayer_graph(ext, det, num_producers, tokbuf):
    """DpmBatchUpdater patches N layers of DPM nodes inside ONE CUDA graph
    in a single call and reproduces per-layer wire + staging outputs bit-exact."""
    page_block = 16
    num_layers = 6
    num_reqs = 8
    pages = 96
    step = make_step_page(
        seed=900 + num_producers * 10 + int(tokbuf),
        page_block=page_block,
        num_requests=num_reqs,
        rows_per_request=1,
        pages=pages,
        remote_frac=0.25,
        tokbuf=tokbuf,
    )
    step.token_to_request = torch.arange(
        num_reqs, dtype=torch.int32, device=step.topk.device
    )
    dev = step.topk.device
    width = step.topk.shape[1]
    active_pages = ((pages + 31) // 32) * 32
    part_pages = 4096
    num_parts = 4
    n_total_arena = part_pages * num_parts
    max_staging_rows = 4096 * page_block

    wires = [[Wire.make(ext) for _ in range(num_producers)] for _ in range(num_layers)]
    prod_slots = torch.arange(num_reqs, dtype=torch.int32, device=dev) % num_producers
    masks_arena = torch.zeros(n_total_arena, dtype=torch.int64, device=dev)
    whole_arena = torch.zeros(n_total_arena, dtype=torch.uint8, device=dev)
    srows_arena = torch.zeros(n_total_arena, dtype=torch.int32, device=dev)

    # Per-layer output buffers so every layer's output stays observable.
    layer_bufs = []
    for _ in range(num_layers):
        layer_bufs.append(
            dict(
                mask_out=torch.empty((num_reqs, width), dtype=torch.uint8, device=dev),
                global_out=torch.empty(
                    (num_reqs, width), dtype=torch.int32, device=dev
                ),
                len_out=torch.empty(num_reqs, dtype=torch.int32, device=dev),
                offsets=torch.empty(num_reqs + 1, dtype=torch.int32, device=dev),
                page_ids=torch.empty(part_pages, dtype=torch.int32, device=dev),
                total=torch.empty(1, dtype=torch.int32, device=dev),
                indices=torch.empty((num_reqs, width), dtype=torch.int32, device=dev),
                counts=torch.empty(num_reqs, dtype=torch.int32, device=dev),
                cand_out=(
                    torch.empty((num_reqs, width), dtype=torch.int32, device=dev)
                    if tokbuf
                    else None
                ),
            )
        )

    tb_kw = {}
    if tokbuf:
        tb = step.tokbuf
        assert tb is not None
        tb_kw = dict(
            tb_tags=tb["tags"],
            tb_last=tb["last"],
            tb_score=tb["score"],
            tb_blocks=tb["blocks"],
            tb_row_ids=tb["row_ids"],
            tb_seq_lens=tb["seq_lens"],
            tb_stats=tb["stats"],
            tb_layer=TOKBUF_LAYER,
            tb_policy=0,
            tb_log2_decay=LOG2_DECAY,
        )

    # Capture all num_layers DPM nodes into a single monolithic CUDA graph.
    cap_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(cap_stream):
        graph.capture_begin(capture_error_mode="thread_local")
        for lid in range(num_layers):
            b = layer_bufs[lid]
            p_idx = lid % num_parts
            p_base = p_idx * part_pages
            slot_base = p_idx * 256
            mp_kw = {}
            if num_producers > 1:
                mp_kw = dict(
                    req_producer_slots=prod_slots,
                    multi_control_ptrs=[w.ptrs[0] for w in wires[lid]],
                    multi_request_ptrs=[w.ptrs[1] for w in wires[lid]],
                    multi_fetch_seqs=[100 + lid * 10 + p for p in range(num_producers)],
                )
            ext.detect_publish_map(
                step.topk,
                step.block_table,
                step.token_to_req,
                step.is_valid,
                b["mask_out"],
                b["global_out"],
                b["len_out"],
                page_block,
                step.page_stride,
                active_pages,
                b["offsets"],
                b["page_ids"],
                b["total"],
                masks_arena[p_base : p_base + part_pages],
                0,
                whole_arena[p_base : p_base + part_pages],
                srows_arena[p_base : p_base + part_pages],
                max_staging_rows,
                step.prefill_ids,
                num_reqs,
                100 + lid * 10,
                lid,
                slot_base,
                wires[lid][0].ptrs[0],
                wires[lid][0].ptrs[1],
                SLOT_WAIT_ITERS,
                0,
                part_pages,
                b["indices"],
                b["counts"],
                cand_out=b["cand_out"],
                **tb_kw,
                **mp_kw,
            )
        graph.capture_end()
    graph.instantiate()

    found = ext.find_all_dpm_nodes(graph.raw_cuda_graph())
    assert [f[0] for f in found] == list(range(num_layers))
    updater = ext.DpmBatchUpdater(graph.raw_cuda_graph(), list(range(num_layers)))
    assert updater.num_nodes() == num_layers

    # Replay 3 rounds with rotating partitions and incrementing fetch_seqs.
    for rnd in range(3):
        for lid in range(num_layers):
            for w in wires[lid]:
                w.control.zero_()
                w.request.zero_()
        fetch_seqs = []
        slot_bases = []
        masks_ptrs = []
        whole_ptrs = []
        rows_ptrs = []
        multi_flat = []
        for lid in range(num_layers):
            p_idx = (lid + rnd + 1) % num_parts
            p_base = p_idx * part_pages
            slot_bases.append(p_idx * 256 + rnd * 16)
            masks_ptrs.append(masks_arena[p_base : p_base + part_pages].data_ptr())
            whole_ptrs.append(whole_arena[p_base : p_base + part_pages].data_ptr())
            rows_ptrs.append(srows_arena[p_base : p_base + part_pages].data_ptr())
            if num_producers > 1:
                seqs = [500 + rnd * 100 + lid * 10 + p for p in range(num_producers)]
                multi_flat.extend(seqs)
                fetch_seqs.append(seqs[0])
            else:
                fetch_seqs.append(500 + rnd * 100 + lid)

        updater.update(
            graph.raw_cuda_graph_exec(),
            fetch_seqs,
            slot_bases,
            [part_pages] * num_layers,
            [part_pages] * num_layers,
            masks_ptrs,
            whole_ptrs,
            [part_pages] * num_layers,
            rows_ptrs,
            [max_staging_rows] * num_layers,
            multi_flat,
            num_producers if num_producers > 1 else 0,
        )
        graph.replay()
        torch.accelerator.synchronize()

        for lid in range(num_layers):
            expected_layer = lid
            for p in range(num_producers):
                hdr = wires[lid][p].request[:16].view(torch.int32).cpu().tolist()
                ctl = wires[lid][p].control[:4].cpu().tolist()
                exp_seq = (
                    multi_flat[lid * num_producers + p]
                    if num_producers > 1
                    else fetch_seqs[lid]
                )
                assert ctl[0] == 1  # request_ready
                assert hdr[0] == exp_seq  # fetch_seq
                assert hdr[1] == expected_layer  # layer_index
                assert hdr[3] == slot_bases[lid]  # staging_slot_base
            # Verify staging_token_indices reflects updated slot_base!
            b = layer_bufs[lid]
            cnt0 = int(b["counts"][0].item())
            if cnt0 > 0:
                min_idx = int(b["indices"][0, :cnt0].min().item())
                assert min_idx >= slot_bases[lid] * page_block


@pytest.mark.parametrize("num_reqs", [1, 8, 24, 32, 36])
@pytest.mark.parametrize("num_producers", [1, 4])
@pytest.mark.parametrize("dpm_threads", [512, 1024])
@pytest.mark.parametrize("tb_policy", [0, 1])
def test_dpm_dead_store_pruning_and_variants_bit_exact(
    ext, monkeypatch, num_reqs, num_producers, dpm_threads, tb_policy
):
    """DPM with flags=7 (SkipPlanOut|SkipTailFill|SkipTbStats), kLrfu=0/1,
    warp-parallel scan (<=32) & >32 fallback, and 512/1024 threads matches
    flags=0 bit-exact on wire, mask_out, active local/remote indices, counts,
    cand_out, and tokbuf directory updates."""
    monkeypatch.setenv("UNIFIED_KV_DPM_THREADS", str(dpm_threads))
    page_block = 16
    pages = 96
    step = make_step_page(
        seed=1200 + num_reqs * 7 + num_producers * 3 + dpm_threads + tb_policy,
        page_block=page_block,
        num_requests=num_reqs,
        rows_per_request=1,
        pages=pages,
        remote_frac=0.35,
        tokbuf=True,
    )
    step.token_to_request = torch.arange(
        num_reqs, dtype=torch.int32, device=step.topk.device
    )
    # Real requests own disjoint token-buffer IDs with unique tags per layer;
    # make_step_page's default small fixture wraps buffer IDs when num_reqs >= 8.
    assert step.tokbuf is not None
    dev = step.topk.device
    slots = step.tokbuf["tags"].shape[2]
    num_layers_tb = step.tokbuf["tags"].shape[1]
    blks_per_id = step.tokbuf["blocks"].shape[1]
    gen_tb = torch.Generator(device="cpu").manual_seed(777 + num_reqs)
    tags_new = torch.full((num_reqs, num_layers_tb, slots), -1, dtype=torch.int32)
    for r in range(num_reqs):
        uniq = torch.randperm(pages * page_block, generator=gen_tb, dtype=torch.int32)[
            :slots
        ]
        tags_new[r, TOKBUF_LAYER] = uniq
    step.tokbuf = dict(
        tags=tags_new.to(dev),
        last=torch.randint(
            1,
            500,
            (num_reqs, num_layers_tb, slots),
            generator=gen_tb,
            dtype=torch.int32,
        ).to(dev),
        score=torch.ones(
            (num_reqs, num_layers_tb, slots), dtype=torch.float32, device=dev
        ),
        blocks=torch.arange(
            10000, 10000 + num_reqs * blks_per_id, dtype=torch.int32, device=dev
        ).view(num_reqs, blks_per_id),
        row_ids=torch.arange(num_reqs, dtype=torch.int32, device=dev),
        seq_lens=torch.arange(
            1000, 1000 + num_reqs * 7, 7, dtype=torch.int32, device=dev
        ),
        stats=torch.zeros((num_layers_tb, 8), dtype=torch.int64, device=dev),
    )
    width = step.topk.shape[1]
    active_pages = ((pages + 31) // 32) * 32
    cap = 8192
    max_staging_rows = cap * page_block
    slot_base = 32
    prod_slots = torch.arange(num_reqs, dtype=torch.int32, device=dev) % num_producers

    def _run(flags: int):
        wires = [Wire.make(ext) for _ in range(num_producers)]
        tb = clone_tables(step.tokbuf)
        assert tb is not None
        mask_out = torch.full((num_reqs, width), 77, dtype=torch.uint8, device=dev)
        global_out = torch.full((num_reqs, width), -9, dtype=torch.int32, device=dev)
        len_out = torch.full((num_reqs,), -9, dtype=torch.int32, device=dev)
        offsets = torch.full((num_reqs + 1,), -9, dtype=torch.int32, device=dev)
        page_ids = torch.full((cap,), -9, dtype=torch.int32, device=dev)
        total = torch.full((1,), -9, dtype=torch.int32, device=dev)
        row_masks = torch.full((cap,), -9, dtype=torch.int64, device=dev)
        whole = torch.full((cap,), 77, dtype=torch.uint8, device=dev)
        srows = torch.full((cap,), -9, dtype=torch.int32, device=dev)
        indices = torch.full((num_reqs, width), -9, dtype=torch.int32, device=dev)
        counts = torch.full((num_reqs,), -9, dtype=torch.int32, device=dev)
        cand_out = torch.full((num_reqs, width), -9, dtype=torch.int32, device=dev)
        mp_kw = {}
        if num_producers > 1:
            mp_kw = dict(
                req_producer_slots=prod_slots,
                multi_control_ptrs=[w.ptrs[0] for w in wires],
                multi_request_ptrs=[w.ptrs[1] for w in wires],
                multi_fetch_seqs=[700 + p for p in range(num_producers)],
            )
        ext.detect_publish_map(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            mask_out,
            global_out,
            len_out,
            page_block,
            step.page_stride,
            active_pages,
            offsets,
            page_ids,
            total,
            row_masks,
            0,
            whole,
            srows,
            max_staging_rows,
            step.prefill_ids,
            num_reqs,
            700,
            LAYER,
            slot_base,
            wires[0].ptrs[0],
            wires[0].ptrs[1],
            SLOT_WAIT_ITERS,
            0,
            cap,
            indices,
            counts,
            cand_out=cand_out,
            tb_tags=tb["tags"],
            tb_last=tb["last"],
            tb_score=tb["score"],
            tb_blocks=tb["blocks"],
            tb_row_ids=tb["row_ids"],
            tb_seq_lens=tb["seq_lens"],
            tb_stats=tb["stats"],
            tb_layer=TOKBUF_LAYER,
            tb_policy=tb_policy,
            tb_log2_decay=LOG2_DECAY,
            flags=flags,
            **mp_kw,
        )
        torch.accelerator.synchronize()
        return dict(
            wires=wires,
            tb=tb,
            mask_out=mask_out,
            global_out=global_out,
            len_out=len_out,
            offsets=offsets,
            page_ids=page_ids,
            total=total,
            row_masks=row_masks,
            whole=whole,
            srows=srows,
            indices=indices,
            counts=counts,
            cand_out=cand_out,
        )

    ref = _run(flags=0)
    pruned = _run(flags=7)

    assert torch.equal(pruned["mask_out"], ref["mask_out"])
    assert torch.equal(pruned["len_out"], ref["len_out"])
    assert torch.equal(pruned["counts"], ref["counts"])
    assert torch.equal(pruned["cand_out"], ref["cand_out"])
    assert torch.equal(pruned["tb"]["last"], ref["tb"]["last"])
    assert torch.equal(pruned["tb"]["score"], ref["tb"]["score"])
    # SkipTbStats leaves tb_stats untouched (all zeros).
    assert int(pruned["tb"]["stats"].abs().sum().item()) == 0
    # SkipPlanOut leaves plan buffers untouched (-9 / 77 sentinel).
    assert torch.all(pruned["offsets"] == -9)
    assert int(pruned["total"].item()) == -9
    assert torch.all(pruned["page_ids"] == -9)
    assert torch.all(pruned["row_masks"] == -9)
    assert torch.all(pruned["whole"] == 77)
    assert torch.all(pruned["srows"] == -9)
    # Active prefixes of global_out & staging_token_indices match bit-exact.
    for r in range(num_reqs):
        ln = int(ref["len_out"][r].item())
        rn = int(ref["counts"][r].item())
        assert torch.equal(pruned["global_out"][r, :ln], ref["global_out"][r, :ln])
        assert torch.equal(pruned["indices"][r, :rn], ref["indices"][r, :rn])
        if ln < width:
            assert torch.all(pruned["global_out"][r, ln:] == -9)
        if rn < width:
            assert torch.all(pruned["indices"][r, rn:] == -9)
    # Wire payloads to every producer match bit-exact!
    for p in range(num_producers):
        assert_same_wire(pruned["wires"][p], ref["wires"][p])


@pytest.mark.parametrize("next_n", [2, 3, 4])
@pytest.mark.parametrize("num_requests", [1, 4, 12, 24])
@pytest.mark.parametrize("use_tokbuf", [False, True])
@pytest.mark.parametrize("num_producers", [1, 4])
def test_multi_token_dpm_bit_exact_vs_reference(
    det, ext, next_n, num_requests, use_tokbuf, num_producers
):
    """Multi-token ukv_detect_publish_map_p16_kernel (next_n in {2, 3}) matches
    the reference detect_mark + publish_and_map chain bit-for-bit, including
    overlapping/disjoint cold pages across draft tokens, tokbuf hits, and
    multi-producer fan-out."""
    page_block = 16
    assert ext.can_detect_publish_map(num_requests, 2048, use_tokbuf, 256, next_n)
    step = make_step_page(
        seed=1503
        + next_n * 1000
        + num_requests * 10
        + (100 if use_tokbuf else 0)
        + num_producers,
        page_block=page_block,
        num_requests=num_requests,
        rows_per_request=next_n,
        pages=1024,
        remote_frac=0.45,
        tokbuf=use_tokbuf,
    )
    if use_tokbuf and step.tokbuf is not None:
        unique_ids = torch.arange(num_requests, dtype=torch.int32, device="cuda")
        new_tags = torch.full_like(step.tokbuf["tags"], -1)
        for r in range(num_requests):
            old_bid = int(step.tokbuf["row_ids"][r].item())
            if old_bid >= 0:
                vals = step.tokbuf["tags"][old_bid, TOKBUF_LAYER]
                uniq = torch.unique(vals[vals >= 0])
                new_tags[r, TOKBUF_LAYER, : uniq.numel()] = uniq
            else:
                unique_ids[r] = -1
        step.tokbuf["tags"] = new_tags
        step.tokbuf["row_ids"] = unique_ids

    # Enforce uniform ordinal layout: request r owns rows [r * next_n, (r + 1) * next_n).
    uniform_ordinals = torch.arange(
        num_requests, dtype=torch.int32, device="cuda"
    ).repeat_interleave(next_n)
    step.token_to_req = uniform_ordinals
    step.token_to_request = uniform_ordinals
    # Introduce realistic cross-draft-token overlap (first half of row j>0 shares
    # tokens with row 0 of the same request; second half has independent tokens).
    for r in range(num_requests):
        base_row = step.topk[r * next_n]
        half = base_row.numel() // 2
        for j in range(1, next_n):
            step.topk[r * next_n + j, :half] = base_row[:half]

    wide_bt = torch.full((num_requests, 4096), -1, dtype=torch.int32, device="cuda")
    wide_bt[:, : step.block_table.shape[1]] = step.block_table
    step.block_table = wide_bt
    active_pages = 2048

    rows = step.topk.shape[0]
    assert rows == num_requests * next_n
    i32 = dict(dtype=torch.int32, device="cuda")
    ws_ref = _workspace(step)
    ws_dpm = _workspace(step)
    tables_ref = clone_tables(step.tokbuf) if use_tokbuf else None
    tables_dpm = clone_tables(step.tokbuf) if use_tokbuf else None
    cand_ref = torch.zeros_like(step.topk) if use_tokbuf else None
    cand_dpm = torch.zeros_like(step.topk) if use_tokbuf else None

    part_pages = 65536
    max_staging_rows = 32768 * page_block
    masks_out = torch.zeros(part_pages, dtype=torch.int64, device="cuda")
    whole_out = torch.zeros(part_pages, dtype=torch.uint8, device="cuda")
    srows_out = torch.zeros(part_pages, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(num_requests + 1, **i32)
    page_ids = torch.zeros(part_pages, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.zeros_like(step.topk)
    counts = torch.zeros(rows, **i32)

    wires = [Wire.make(ext) for _ in range(num_producers)]
    prod_slots = (
        torch.tensor([i % num_producers for i in range(num_requests)], **i32)
        if num_producers > 1
        else None
    )
    fseqs = [81000 + p for p in range(num_producers)]
    slot_base = 128

    # Reference detect_compact_global
    if use_tokbuf:
        assert tables_ref is not None
        det.detect_compact_global_tokbuf(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws_ref,
            page_block,
            *tokbuf_args(tables_ref),
            cand_out=cand_ref,
        )
    else:
        det.detect_compact_global(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            *ws_ref,
            page_block,
        )

    tb_kw = {}
    if use_tokbuf:
        assert tables_dpm is not None
        tb_t = tokbuf_args(tables_dpm)
        tb_kw = dict(
            cand_out=cand_dpm,
            tb_tags=tb_t[0],
            tb_last=tb_t[1],
            tb_score=tb_t[2],
            tb_blocks=tb_t[3],
            tb_row_ids=tb_t[4],
            tb_seq_lens=tb_t[5],
            tb_stats=tb_t[6],
            tb_layer=tb_t[7],
            tb_policy=tb_t[8],
            tb_log2_decay=tb_t[9],
        )
    mp_kw = {}
    if num_producers > 1:
        mp_kw = dict(
            req_producer_slots=prod_slots,
            multi_control_ptrs=[w.ptrs[0] for w in wires],
            multi_request_ptrs=[w.ptrs[1] for w in wires],
            multi_fetch_seqs=fseqs,
        )
    ext.detect_publish_map(
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        ws_dpm[3],
        ws_dpm[4],
        ws_dpm[5],
        page_block,
        step.page_stride,
        active_pages,
        offsets,
        page_ids,
        total,
        masks_out,
        0,
        whole_out,
        srows_out,
        max_staging_rows,
        step.prefill_ids,
        step.num_requests,
        fseqs[0],
        LAYER,
        slot_base,
        wires[0].ptrs[0],
        wires[0].ptrs[1],
        SLOT_WAIT_ITERS,
        0,
        part_pages,
        indices,
        counts,
        **tb_kw,
        **mp_kw,
    )
    torch.accelerator.synchronize()

    assert torch.equal(ws_dpm[3], ws_ref[3])
    assert torch.equal(ws_dpm[4], ws_ref[4])
    assert torch.equal(ws_dpm[5], ws_ref[5])
    if use_tokbuf:
        assert cand_dpm is not None and cand_ref is not None
        assert tables_dpm is not None and tables_ref is not None
        assert torch.equal(cand_dpm, cand_ref)
        assert torch.equal(tables_dpm["last"], tables_ref["last"])
        assert torch.equal(tables_dpm["score"], tables_ref["score"])
        assert torch.equal(tables_dpm["stats"], tables_ref["stats"])

    # Reference detect_mark + publish_and_map
    acc_ref = Accumulators(step.page_stride)
    ref_wires = [Wire.make(ext) for _ in range(num_producers)]
    ref_offsets = torch.zeros(num_requests + 1, **i32)
    ref_pages = torch.zeros(part_pages, **i32)
    ref_total = torch.zeros(1, **i32)
    ref_masks = torch.zeros(part_pages, dtype=torch.int64, device="cuda")
    ref_whole = torch.zeros(part_pages, dtype=torch.uint8, device="cuda")
    ref_srows = torch.zeros(part_pages, dtype=torch.int32, device="cuda")
    ref_indices = torch.zeros_like(step.topk)
    ref_counts = torch.zeros(rows, **i32)
    ws_tmp = _workspace(step)
    tables_tmp = clone_tables(step.tokbuf) if use_tokbuf else None
    if use_tokbuf:
        assert tables_tmp is not None
        det.detect_mark_tokbuf(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            None,
            None,
            None,
            ws_tmp[3],
            ws_tmp[4],
            ws_tmp[5],
            page_block,
            *tokbuf_args(tables_tmp),
            step.token_to_request,
            step.num_requests,
            acc_ref.page_stride,
            acc_ref.bitmap,
            acc_ref.row_mask_acc,
            None,
            ref_wires[0].ptrs[0],
            False,
            None,
            None,
        )
    else:
        det.detect_mark(
            step.topk,
            step.block_table,
            step.token_to_req,
            step.is_valid,
            None,
            None,
            None,
            ws_tmp[3],
            ws_tmp[4],
            ws_tmp[5],
            page_block,
            step.token_to_request,
            step.num_requests,
            acc_ref.page_stride,
            acc_ref.bitmap,
            acc_ref.row_mask_acc,
            None,
            ref_wires[0].ptrs[0],
            False,
            None,
        )
    mp_ref_kw = {}
    if num_producers > 1:
        mp_ref_kw = dict(
            req_producer_slots=prod_slots,
            multi_control_ptrs=[w.ptrs[0] for w in ref_wires],
            multi_request_ptrs=[w.ptrs[1] for w in ref_wires],
            multi_fetch_seqs=fseqs,
        )
    ext.publish_and_map(
        acc_ref.bitmap,
        acc_ref.row_mask_acc,
        None,
        acc_ref.sync,
        acc_ref.page_stride,
        ref_offsets,
        ref_pages,
        ref_total,
        ref_masks,
        0,
        ref_whole,
        step.prefill_ids,
        step.num_requests,
        fseqs[0],
        LAYER,
        slot_base,
        *ref_wires[0].ptrs,
        SLOT_WAIT_ITERS,
        0,
        part_pages,
        step.topk,
        ws_tmp[3].view(torch.bool),
        step.is_valid,
        step.token_to_request,
        page_block,
        ref_indices,
        ref_counts,
        staging_rows_out=ref_srows,
        max_staging_rows=max_staging_rows,
        **mp_ref_kw,
    )
    torch.accelerator.synchronize()
    acc_ref.assert_clean()

    n = int(total.item())
    assert n == int(ref_total.item())
    assert torch.equal(offsets, ref_offsets)
    assert torch.equal(page_ids[:n], ref_pages[:n])
    assert torch.equal(masks_out[:n], ref_masks[:n])
    assert torch.equal(whole_out[:n], ref_whole[:n])
    assert torch.equal(srows_out[:n], ref_srows[:n])
    assert torch.equal(indices, ref_indices)
    assert torch.equal(counts, ref_counts)
    for p in range(num_producers):
        assert_same_wire(wires[p], ref_wires[p])

    # Also verify follower_only flag (1 << 3): does not publish request_ready,
    # stamps fetch_seq for producers with misses, and reproduces indices/counts.
    fol_wires = [Wire.make(ext) for _ in range(num_producers)]
    fol_indices = torch.zeros_like(step.topk)
    fol_counts = torch.zeros(rows, **i32)
    fol_ws = _workspace(step)
    fol_tables = clone_tables(step.tokbuf) if use_tokbuf else None
    fol_tb_kw = {}
    if use_tokbuf:
        assert fol_tables is not None
        tb_t = tokbuf_args(fol_tables)
        fol_tb_kw = dict(
            cand_out=torch.zeros_like(step.topk),
            tb_tags=tb_t[0],
            tb_last=tb_t[1],
            tb_score=tb_t[2],
            tb_blocks=tb_t[3],
            tb_row_ids=tb_t[4],
            tb_seq_lens=tb_t[5],
            tb_stats=tb_t[6],
            tb_layer=tb_t[7],
            tb_policy=tb_t[8],
            tb_log2_decay=tb_t[9],
        )
    fol_mp_kw = {}
    if num_producers > 1:
        fol_mp_kw = dict(
            req_producer_slots=prod_slots,
            multi_control_ptrs=[w.ptrs[0] for w in fol_wires],
            multi_request_ptrs=[w.ptrs[1] for w in fol_wires],
            multi_fetch_seqs=fseqs,
        )
    ext.detect_publish_map(
        step.topk,
        step.block_table,
        step.token_to_req,
        step.is_valid,
        fol_ws[3],
        fol_ws[4],
        fol_ws[5],
        page_block,
        step.page_stride,
        active_pages,
        torch.zeros_like(offsets),
        torch.zeros_like(page_ids),
        torch.zeros_like(total),
        torch.zeros_like(masks_out),
        0,
        torch.zeros_like(whole_out),
        torch.zeros_like(srows_out),
        max_staging_rows,
        step.prefill_ids,
        step.num_requests,
        fseqs[0],
        LAYER,
        slot_base,
        fol_wires[0].ptrs[0],
        fol_wires[0].ptrs[1],
        SLOT_WAIT_ITERS,
        0,
        part_pages,
        fol_indices,
        fol_counts,
        flags=(1 << 3),
        **fol_tb_kw,
        **fol_mp_kw,
    )
    torch.accelerator.synchronize()
    assert torch.equal(fol_ws[3], ws_ref[3])
    assert torch.equal(fol_ws[4], ws_ref[4])
    assert torch.equal(fol_ws[5], ws_ref[5])
    assert torch.equal(fol_indices, ref_indices)
    assert torch.equal(fol_counts, ref_counts)
    for p in range(num_producers):
        # Follower never sets request_ready.
        assert int(fol_wires[p].control[0].item()) == 0
        # If producer p had misses, follower stamps its fetch_seq word (index 0).
        if int(ref_wires[p].control[0].item()) == 1:
            assert int(fol_wires[p].request.view(torch.int32)[0].item()) == fseqs[p]


@pytest.mark.parametrize("next_n", [2, 3, 4])
@pytest.mark.parametrize("num_producers", [1, 4])
@pytest.mark.parametrize("tokbuf", [False, True])
def test_multi_token_dpm_batch_updater_500x_replay(
    ext, det, next_n, num_producers, tokbuf
):
    """DpmBatchUpdater patches N layers of multi-token DPM nodes inside ONE
    monolithic CUDA graph and replays 500x cleanly with rotating partitions."""
    page_block = 16
    num_layers = 6
    num_reqs = 12
    num_tokens = num_reqs * next_n
    pages = 96
    step = make_step_page(
        seed=2900 + next_n * 100 + num_producers * 10 + int(tokbuf),
        page_block=page_block,
        num_requests=num_reqs,
        rows_per_request=next_n,
        pages=pages,
        remote_frac=0.30,
        tokbuf=tokbuf,
    )
    uniform_ordinals = torch.arange(
        num_reqs, dtype=torch.int32, device=step.topk.device
    ).repeat_interleave(next_n)
    step.token_to_req = uniform_ordinals
    step.token_to_request = uniform_ordinals
    dev = step.topk.device
    width = step.topk.shape[1]
    active_pages = ((pages + 31) // 32) * 32
    part_pages = 8192
    num_parts = 4
    n_total_arena = part_pages * num_parts
    max_staging_rows = 8192 * page_block

    wires = [[Wire.make(ext) for _ in range(num_producers)] for _ in range(num_layers)]
    prod_slots = torch.arange(num_reqs, dtype=torch.int32, device=dev) % num_producers
    masks_arena = torch.zeros(n_total_arena, dtype=torch.int64, device=dev)
    whole_arena = torch.zeros(n_total_arena, dtype=torch.uint8, device=dev)
    srows_arena = torch.zeros(n_total_arena, dtype=torch.int32, device=dev)

    layer_bufs = []
    for _ in range(num_layers):
        layer_bufs.append(
            dict(
                mask_out=torch.empty((num_tokens, width), dtype=torch.uint8, device=dev),
                global_out=torch.empty(
                    (num_tokens, width), dtype=torch.int32, device=dev
                ),
                len_out=torch.empty(num_tokens, dtype=torch.int32, device=dev),
                offsets=torch.empty(num_reqs + 1, dtype=torch.int32, device=dev),
                page_ids=torch.empty(part_pages, dtype=torch.int32, device=dev),
                total=torch.empty(1, dtype=torch.int32, device=dev),
                indices=torch.empty((num_tokens, width), dtype=torch.int32, device=dev),
                counts=torch.empty(num_tokens, dtype=torch.int32, device=dev),
                cand_out=(
                    torch.empty((num_tokens, width), dtype=torch.int32, device=dev)
                    if tokbuf
                    else None
                ),
            )
        )

    tb_kw = {}
    if tokbuf:
        tb = step.tokbuf
        assert tb is not None
        tb_kw = dict(
            tb_tags=tb["tags"],
            tb_last=tb["last"],
            tb_score=tb["score"],
            tb_blocks=tb["blocks"],
            tb_row_ids=tb["row_ids"],
            tb_seq_lens=tb["seq_lens"],
            tb_stats=tb["stats"],
            tb_layer=TOKBUF_LAYER,
            tb_policy=0,
            tb_log2_decay=LOG2_DECAY,
        )

    cap_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(cap_stream):
        graph.capture_begin(capture_error_mode="thread_local")
        for lid in range(num_layers):
            b = layer_bufs[lid]
            p_idx = lid % num_parts
            p_base = p_idx * part_pages
            slot_base = p_idx * 256
            mp_kw = {}
            if num_producers > 1:
                mp_kw = dict(
                    req_producer_slots=prod_slots,
                    multi_control_ptrs=[w.ptrs[0] for w in wires[lid]],
                    multi_request_ptrs=[w.ptrs[1] for w in wires[lid]],
                    multi_fetch_seqs=[100 + lid * 10 + p for p in range(num_producers)],
                )
            ext.detect_publish_map(
                step.topk,
                step.block_table,
                step.token_to_req,
                step.is_valid,
                b["mask_out"],
                b["global_out"],
                b["len_out"],
                page_block,
                step.page_stride,
                active_pages,
                b["offsets"],
                b["page_ids"],
                b["total"],
                masks_arena[p_base : p_base + part_pages],
                0,
                whole_arena[p_base : p_base + part_pages],
                srows_arena[p_base : p_base + part_pages],
                max_staging_rows,
                step.prefill_ids,
                num_reqs,
                100 + lid * 10,
                lid,
                slot_base,
                wires[lid][0].ptrs[0],
                wires[lid][0].ptrs[1],
                SLOT_WAIT_ITERS,
                0,
                part_pages,
                b["indices"],
                b["counts"],
                cand_out=b["cand_out"],
                **tb_kw,
                **mp_kw,
            )
        graph.capture_end()
    graph.instantiate()

    found = ext.find_all_dpm_nodes(graph.raw_cuda_graph())
    assert [f[0] for f in found] == list(range(num_layers))
    updater = ext.DpmBatchUpdater(graph.raw_cuda_graph(), list(range(num_layers)))
    assert updater.num_nodes() == num_layers

    # Pre-allocate per-round metadata and replay 500x.
    for rnd in range(500):
        for lid in range(num_layers):
            for w in wires[lid]:
                w.control.zero_()
                w.request.zero_()
        fetch_seqs = []
        slot_bases = []
        masks_ptrs = []
        whole_ptrs = []
        rows_ptrs = []
        multi_flat = []
        for lid in range(num_layers):
            p_idx = (lid + rnd + 1) % num_parts
            p_base = p_idx * part_pages
            slot_bases.append(p_idx * 256 + (rnd % 16) * 16)
            masks_ptrs.append(masks_arena[p_base : p_base + part_pages].data_ptr())
            whole_ptrs.append(whole_arena[p_base : p_base + part_pages].data_ptr())
            rows_ptrs.append(srows_arena[p_base : p_base + part_pages].data_ptr())
            if num_producers > 1:
                seqs = [1000 + rnd * 100 + lid * 10 + p for p in range(num_producers)]
                multi_flat.extend(seqs)
                fetch_seqs.append(seqs[0])
            else:
                fetch_seqs.append(1000 + rnd * 100 + lid)

        updater.update(
            graph.raw_cuda_graph_exec(),
            fetch_seqs,
            slot_bases,
            [part_pages] * num_layers,
            [part_pages] * num_layers,
            masks_ptrs,
            whole_ptrs,
            [part_pages] * num_layers,
            rows_ptrs,
            [max_staging_rows] * num_layers,
            multi_flat,
            num_producers if num_producers > 1 else 0,
        )
        graph.replay()
        if rnd in (0, 1, 249, 499):
            torch.accelerator.synchronize()
            for lid in range(num_layers):
                for p in range(num_producers):
                    hdr = wires[lid][p].request[:16].view(torch.int32).cpu().tolist()
                    ctl = wires[lid][p].control[:4].cpu().tolist()
                    exp_seq = (
                        multi_flat[lid * num_producers + p]
                        if num_producers > 1
                        else fetch_seqs[lid]
                    )
                    assert ctl[0] == 1
                    assert hdr[0] == exp_seq
                    assert hdr[1] == lid
                    assert hdr[3] == slot_bases[lid]
                # All layers have identical inputs, so counts must match layer 0.
                assert torch.equal(layer_bufs[lid]["counts"], layer_bufs[0]["counts"])
                assert torch.equal(layer_bufs[lid]["len_out"], layer_bufs[0]["len_out"])


@pytest.mark.parametrize("next_n", [1, 2, 3])
@pytest.mark.parametrize("local_b", [1, 4, 8])
def test_cooperative_topk_pdl_2d_lengths(det, next_n, local_b):
    """Verify cooperative_topk_pdl handles 2D contiguous lengths (local_B, next_n)."""
    if not hasattr(det, "cooperative_topk_pdl"):
        pytest.skip("detect extension predates cooperative_topk_pdl")
    num_rows = local_b * next_n
    if num_rows > 32:
        pytest.skip("cooperative_topk_pdl supports <= 32 rows")
    k = 2048
    max_len = 8192
    gen = torch.Generator(device="cuda").manual_seed(777 + next_n * 10 + local_b)
    logits = torch.randn((num_rows, max_len), dtype=torch.float32, device="cuda", generator=gen)
    # 2D contiguous lengths [local_b, next_n] with distinct seq_lens per draft token.
    base = torch.randint(3000, max_len - 4, (local_b, 1), dtype=torch.int32, device="cuda", generator=gen)
    offsets = torch.arange(next_n, dtype=torch.int32, device="cuda").unsqueeze(0)
    lengths_2d = (base + offsets).contiguous()
    assert lengths_2d.shape == (local_b, next_n) and lengths_2d.is_contiguous()

    out = torch.full((num_rows, k), -1, dtype=torch.int32, device="cuda")
    ws = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    det.cooperative_topk_pdl(logits, lengths_2d, out, ws, k)
    torch.accelerator.synchronize()

    flat_lens = lengths_2d.view(-1)
    for r in range(num_rows):
        sl = int(flat_lens[r].item())
        got = out[r]
        assert int((got >= 0).sum().item()) == k
        assert int(got.max().item()) < sl
        # Every selected logit must be >= the k-th largest logit in [0, sl).
        ref_vals = torch.topk(logits[r, :sl], k).values
        got_vals = logits[r, got.long()]
        assert float(got_vals.min().item()) >= float(ref_vals.min().item()) - 1e-5
        assert got.unique().numel() == k

