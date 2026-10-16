# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 two-source decode under Unified KV partial residency.

Remote pages are byte copies of the producer's pages in the staging arena. The
two-source kernel reads each top-k entry from the pool or from staging in the
baseline entry order and chunking, so it must reproduce the single-source
result bit for bit.
"""

import threading

import pytest
import torch

from vllm.compilation.layout_graph import LayoutGraphCache
from vllm.models.minimax_m3.common.ops.index_topk import minimax_m3_index_decode
from vllm.models.minimax_m3.common.ops.sparse_attn import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_sparse_attn_decode,
)
from vllm.v1.unified_kv.sparse_gqa_split import (
    persistent_page_view,
    resolve_split_sources,
    staging_kv_view,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

PAGE = SPARSE_BLOCK_SIZE
HEAD_DIM = 128
GQA = 16
TOPK = 16
SEQ_LENS = (1000, 517, 2048, 128)


def _paged(num_blocks: int, kv_heads: int, layout: str, pad: int) -> torch.Tensor:
    """Logical ``[blocks, 2, PAGE, kv_heads, dim]`` pages with a padded stride."""
    page_elems = 2 * PAGE * kv_heads * HEAD_DIM
    raw = torch.empty(num_blocks, page_elems + pad, dtype=torch.bfloat16, device="cuda")
    pages = raw[:, :page_elems]
    if layout == "NHD":
        return pages.view(num_blocks, 2, PAGE, kv_heads, HEAD_DIM)
    return pages.view(num_blocks, 2, kv_heads, PAGE, HEAD_DIM).permute(0, 1, 3, 2, 4)


def _choose(pool: list[int], gen: torch.Generator) -> list[int]:
    order = torch.randperm(len(pool), generator=gen).tolist()
    picked = [pool[i] for i in order[:TOPK]]
    return picked + [-1] * (TOPK - len(picked))


def _case(kv_heads: int, layout: str, remote_fraction: float, split_heads: bool):
    gen = torch.Generator().manual_seed(1234)
    pages_per_req = [-(-seq // PAGE) for seq in SEQ_LENS]
    num_blocks = sum(pages_per_req) + 8
    kv = _paged(num_blocks, kv_heads, layout, pad=192)
    kv.copy_(torch.randn(kv.shape, generator=gen).to(kv.dtype))
    perm = torch.randperm(num_blocks, generator=gen).tolist()
    block_table = torch.zeros(len(SEQ_LENS), max(pages_per_req), dtype=torch.int32)
    remote: set[tuple[int, int]] = set()
    cursor = 0
    for req, num_pages in enumerate(pages_per_req):
        for page in range(num_pages):
            block_table[req, page] = perm[cursor]
            cursor += 1
            # The tail page is always local: generation writes into it.
            if page < num_pages - 1 and torch.rand(1, generator=gen) < remote_fraction:
                remote.add((req, page))
    topk = torch.full((kv_heads, len(SEQ_LENS), TOPK), -1, dtype=torch.int32)
    for req, num_pages in enumerate(pages_per_req):
        for head in range(kv_heads):
            pool = list(range(num_pages))
            if split_heads:
                # An empty selection has no defined output; M3 always selects
                # at least the local page.
                is_remote = head % 2 == 1
                pool = [p for p in pool if ((req, p) in remote) == is_remote] or pool
            topk[head, req] = torch.tensor(_choose(pool, gen), dtype=torch.int32)
    q = torch.randn(len(SEQ_LENS), GQA * kv_heads, HEAD_DIM, generator=gen)
    return (
        kv,
        block_table.cuda(),
        topk.cuda(),
        q.to(torch.bfloat16).cuda(),
        torch.tensor(SEQ_LENS, dtype=torch.int32, device="cuda"),
        remote,
    )


def _decode(q, kv, topk, block_table, seq_lens, **two_source) -> torch.Tensor:
    out = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q,
        kv,
        topk,
        block_table,
        seq_lens,
        kv.shape[3],
        HEAD_DIM**-0.5,
        out,
        1,
        **two_source,
    )
    return out


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    ("kv_heads", "remote_fraction", "split_heads"),
    [
        (1, 0.0, False),
        (1, 0.5, False),
        (1, 1.0, False),
        (2, 0.5, False),
        (2, 0.5, True),
    ],
)
def test_two_source_decode_is_bitwise_identical(
    layout, kv_heads, remote_fraction, split_heads
):
    kv, block_table, topk, q, seq_lens, remote = _case(
        kv_heads, layout, remote_fraction, split_heads
    )
    expected = _decode(q, kv, topk, block_table, seq_lens)

    staging = _paged(len(remote) + 2, kv_heads, layout, pad=64)
    slot_of = {}
    for slot, (req, page) in enumerate(sorted(remote)):
        block = int(block_table[req, page])
        staging[slot].copy_(kv[block])
        kv[block].fill_(float("nan"))
        slot_of[(req, page)] = slot
    local_pages = torch.full_like(topk, -1)
    staging_slots = torch.full_like(topk, -1)
    for head in range(kv_heads):
        for req in range(len(SEQ_LENS)):
            for col, page in enumerate(topk[head, req].tolist()):
                if page < 0:
                    continue
                if (req, page) in slot_of:
                    staging_slots[head, req, col] = slot_of[(req, page)]
                else:
                    local_pages[head, req, col] = block_table[req, page]
    for req, page in remote:
        block_table[req, page] = -1

    got = _decode(
        q,
        kv,
        topk,
        block_table,
        seq_lens,
        staging_cache=staging,
        local_pages=local_pages,
        staging_slots=staging_slots,
    )
    assert torch.equal(got, expected)


def test_resolve_sources_restores_entry_positions():
    gen = torch.Generator().manual_seed(7)
    rows, width = 5, TOPK
    kind = torch.randint(0, 3, (rows, width), generator=gen)  # 0 local 1 remote 2 -
    kind[0] = 0
    kind[1] = 1
    kind[2] = 2
    logical = torch.randint(0, 64, (rows, width), generator=gen, dtype=torch.int32)
    physical = torch.randint(0, 999, (rows, width), generator=gen, dtype=torch.int32)
    staged = torch.randint(0, 999, (rows, width), generator=gen, dtype=torch.int32)
    local_pages = torch.where(kind == 0, logical, -1).to(torch.int32)
    remote_pages = torch.where(kind == 1, logical, -1).to(torch.int32)
    local_slots = torch.full((rows, width), -1, dtype=torch.int32)
    staged_indices = torch.full((rows, width), -1, dtype=torch.int32)
    for row in range(rows):
        local_cols = (kind[row] == 0).nonzero().flatten()
        remote_cols = (kind[row] == 1).nonzero().flatten()
        local_slots[row, : len(local_cols)] = physical[row, local_cols] * PAGE
        staged_indices[row, : len(remote_cols)] = staged[row, remote_cols] * PAGE

    pages, slots = resolve_split_sources(
        local_pages.cuda(),
        remote_pages.cuda(),
        local_slots.cuda(),
        staged_indices.cuda(),
        PAGE,
    )
    assert torch.equal(pages.cpu(), torch.where(kind == 0, physical, -1))
    assert torch.equal(slots.cpu(), torch.where(kind == 1, staged, -1))


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_staging_and_persistent_views_alias_page_bytes(layout):
    kv = _paged(6, 1, layout, pad=128)
    kv.copy_(torch.randn(kv.shape).to(kv.dtype))
    page_bytes = 2 * PAGE * HEAD_DIM * kv.element_size()
    arena = torch.zeros(4, page_bytes + 512, dtype=torch.uint8, device="cuda")
    staging_u8 = arena[:, :page_bytes].view(4, PAGE, page_bytes // PAGE)

    with torch.inference_mode():
        persistent = persistent_page_view(kv, PAGE)
        staging = staging_kv_view(staging_u8, kv)
    assert persistent.shape == (6, PAGE, page_bytes // PAGE)
    assert staging.stride()[1:] == kv.stride()[1:]

    # Staging slot 2 receives page 3's bytes, then admission writes slot 2
    # into page 5 from another thread, outside inference mode.
    staging_u8[2].copy_(persistent[3])
    assert torch.equal(staging[2], kv[3])
    errors: list[BaseException] = []

    def admit():
        try:
            index = torch.tensor([5], device="cuda")
            persistent.index_copy_(0, index, staging_u8.index_select(0, index - 3))
            torch.accelerator.synchronize()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=admit)
    worker.start()
    worker.join()
    assert not errors, errors
    assert torch.equal(kv[5], kv[3])


def test_tail_graph_replays_current_inputs():
    kv, block_table, topk, q, seq_lens, _ = _case(1, "NHD", 0.0, False)
    out = torch.empty_like(q)
    cache = LayoutGraphCache("model.layers.0.self_attn", max_layouts=2)
    inputs = (q, kv, topk, block_table, seq_lens, out)

    def tail():
        minimax_m3_sparse_attn_decode(
            q, kv, topk, block_table, seq_lens, 1, HEAD_DIM**-0.5, out, 1
        )

    cache.run(tail, inputs, ())
    assert list(cache.graphs.values()) == [None]
    for step in range(3):
        q.copy_(torch.randn_like(q))
        out.zero_()
        cache.run(tail, inputs, ())
        assert torch.equal(out, _decode(q, kv, topk, block_table, seq_lens)), step
    assert isinstance(next(iter(cache.graphs.values())), torch.cuda.CUDAGraph)

    moved = q.clone()
    cache.run(tail, (moved, *inputs[1:]), ())
    assert len(cache.graphs) == 2
    cache.run(tail, (moved.clone(), *inputs[1:]), ())
    # Least recently used layout (the captured one) is evicted.
    assert len(cache.graphs) == 2
    assert all(graph is None for graph in cache.graphs.values())


def test_indexer_decode_graph_matches_eager():
    gen = torch.Generator().manual_seed(11)
    heads, dim, topk, num_blocks = 1, 128, 16, 160
    seq_lens = torch.tensor([3000, 1100, 4096, 700], dtype=torch.int32, device="cuda")
    reqs = seq_lens.shape[0]
    idx_q = torch.randn(reqs, heads, dim, generator=gen).to(torch.bfloat16).cuda()
    cache_kv = torch.randn(num_blocks, PAGE, dim, generator=gen).to(torch.bfloat16)
    cache_kv = cache_kv.cuda()
    block_table = torch.randperm(num_blocks, generator=gen)[: reqs * 32]
    block_table = block_table.view(reqs, 32).to(torch.int32).cuda()
    out = torch.full((heads, 8, topk), -2, dtype=torch.int32, device="cuda")
    max_seq_len = 4096
    graphs = LayoutGraphCache("indexer")

    def decode(buf):
        minimax_m3_index_decode(
            idx_q,
            cache_kv,
            block_table,
            seq_lens,
            max_seq_len,
            topk,
            1,
            2,
            heads,
            1,
            1,
            out=buf,
        )

    inputs = (idx_q, cache_kv, block_table, seq_lens, out)
    for step in range(4):
        idx_q.copy_(torch.randn(idx_q.shape, generator=gen).to(idx_q.dtype))
        seq_lens.add_(step)  # grows within the same block count
        expected = torch.empty_like(out)
        decode(expected)
        graphs.run(lambda: decode(out), inputs, (max_seq_len // PAGE,))
        assert torch.equal(out[:, :reqs], expected[:, :reqs]), step
    assert isinstance(next(iter(graphs.graphs.values())), torch.cuda.CUDAGraph)
