# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 compressor with VLLM_DSV4_COMPRESSOR_HALO.

The compress kernels read the window rows of a token's own chunk from the
projection output (kv_score + ape) and only earlier rows from the state cache;
save_partial_states skips tokens whose state block is the null block. The
compressed KV must be bitwise identical to the dense path, where every state
row is written and read back.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    compress_norm_rope_store_triton,
)
from vllm.models.deepseek_v4.common.ops.save_partial_states import (
    save_partial_states,
)

ROPE_DIM = 64
RMS_EPS = 1e-6


@dataclass
class _Layout:
    head_dim: int
    compress_ratio: int
    state_block_size: int
    quant_block: int
    token_stride: int
    scale_dim: int
    use_fp4: bool = False

    @property
    def coff(self) -> int:
        return 2 if self.compress_ratio == 4 else 1

    @property
    def state_width(self) -> int:
        return self.coff * self.head_dim

    @property
    def window(self) -> int:
        return self.coff * self.compress_ratio


C4_MAIN = _Layout(512, 4, 4, 64, 576, 8)
C128_MAIN = _Layout(512, 128, 8, 64, 576, 8)
C4_INDEXER = _Layout(128, 4, 4, 128, 128, 4)
C4_INDEXER_FP4 = _Layout(128, 4, 4, 32, 64, 4, use_fp4=True)


def _chunks(layout: _Layout) -> list[tuple[int, int]]:
    """(first position, tokens) per request: unaligned starts, chunks shorter
    than the window, a chunk from 0, and decode-like single tokens."""
    r = layout.compress_ratio
    w = layout.window
    return [
        (0, 3 * r + 1),
        (5 * r + 1, 4 * r),
        (7 * r - 2, w - 3),
        (9 * r - 1, 1),
        (11 * r, 2 * r + 3),
        (13 * r - 3, 3),
    ]


def _make_case(layout: _Layout, chunks: list[tuple[int, int]], null_interior: bool):
    torch.manual_seed(0)
    device = "cuda"
    bs = layout.state_block_size
    w = layout.window
    num_reqs = len(chunks)
    ends = [start + n for start, n in chunks]
    max_blocks = max(-(-e // bs) for e in ends)

    # Dense: every position has a block (ids from 1; 0 is the null block).
    dense_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32)
    next_id = 1
    for i, end in enumerate(ends):
        n = -(-end // bs)
        dense_table[i, :n] = torch.arange(next_id, next_id + n, dtype=torch.int32)
        next_id += n
    halo_table = dense_table.clone()
    if null_interior:
        # Null the blocks whose positions all lie in the chunk but before its
        # window tail, as the scheduler leaves them.
        for i, (start, n) in enumerate(chunks):
            tail = max(0, start + n - w + 1)
            for k in range(-(-start // bs), tail // bs):
                halo_table[i, k] = 0
    num_blocks = next_id

    positions = torch.cat(
        [torch.arange(s, s + n, dtype=torch.int64) for s, n in chunks]
    )
    token_to_req = torch.cat(
        [torch.full((n,), i, dtype=torch.int32) for i, (_, n) in enumerate(chunks)]
    )
    lens = torch.tensor([n for _, n in chunks], dtype=torch.int32)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(lens, 0)

    def slots(table):
        rows = table[token_to_req.long(), positions // bs].long()
        return rows * bs + positions % bs

    num_tokens = positions.numel()
    row_width = 2 * layout.state_width
    # Earlier chunks' states: random history in every block; block 0 (null)
    # holds NaN so any read of it would show.
    state = torch.randn(num_blocks, bs, row_width, dtype=torch.float32)
    state[0] = float("nan")
    kv_score = torch.randn(num_tokens, row_width, dtype=torch.float32)
    ape = torch.randn(layout.compress_ratio, layout.state_width)
    is_boundary = (positions + 1) % layout.compress_ratio == 0
    kv_slots = torch.where(is_boundary, torch.arange(num_tokens), -1)
    kv_block_size = 16
    cache_row = layout.token_stride + layout.scale_dim
    kv_cache = torch.zeros(
        num_tokens // kv_block_size + 1, kv_block_size, cache_row, dtype=torch.uint8
    )
    to = dict(device=device)
    return SimpleNamespace(
        layout=layout,
        dense_table=dense_table.to(**to),
        halo_table=halo_table.to(**to),
        dense_slots=slots(dense_table).to(**to),
        halo_slots=slots(halo_table).to(**to),
        positions=positions.to(**to),
        token_to_req=token_to_req.to(**to),
        query_start_loc=query_start_loc.to(**to),
        state=state.to(**to),
        kv_score=kv_score.to(**to),
        ape=ape.to(**to),
        kv_slots=kv_slots.to(**to),
        kv_cache=kv_cache.to(**to),
        rms_weight=torch.randn(layout.head_dim, dtype=torch.bfloat16, device=device),
        cos_sin=torch.randn(
            int(positions.max()) + 1, ROPE_DIM, dtype=torch.float32, device=device
        ),
    )


def _run(case, halo: bool, backend: str):
    layout = case.layout
    state = case.state.clone()
    kv_cache = case.kv_cache.clone()
    table = case.halo_table if halo else case.dense_table
    slots = case.halo_slots if halo else case.dense_slots
    kv, score = case.kv_score.split([layout.state_width] * 2, dim=-1)
    save_partial_states(
        kv=kv,
        score=score,
        ape=case.ape,
        positions=case.positions,
        state_cache=state,
        slot_mapping=slots,
        block_size=layout.state_block_size,
        state_width=layout.state_width,
        compress_ratio=layout.compress_ratio,
        skip_null_block=halo,
    )
    kwargs = dict(
        state_cache=state,
        num_actual=case.positions.numel(),
        token_to_req_indices=case.token_to_req,
        positions=case.positions,
        slot_mapping=slots,
        block_table=table,
        block_size=layout.state_block_size,
        state_width=layout.state_width,
        cos_sin_cache=case.cos_sin,
        kv_cache=kv_cache,
        k_cache_metadata=SimpleNamespace(slot_mapping=case.kv_slots),
        pdl_kwargs={},
        head_dim=layout.head_dim,
        rope_head_dim=ROPE_DIM,
        compress_ratio=layout.compress_ratio,
        overlap=layout.compress_ratio == 4,
        use_fp4_cache=layout.use_fp4,
        rms_norm_weight=case.rms_weight,
        rms_norm_eps=RMS_EPS,
        quant_block=layout.quant_block,
        token_stride=layout.token_stride,
        scale_dim=layout.scale_dim,
    )
    if halo:
        kwargs.update(
            kv_score=case.kv_score,
            ape=case.ape,
            query_start_loc=case.query_start_loc,
        )
    if backend == "cutedsl":
        pytest.importorskip("cutlass")
        from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
            compress_norm_rope_store_cutedsl,
        )

        compress_norm_rope_store_cutedsl(**kwargs)
    else:
        compress_norm_rope_store_triton(**kwargs)
    torch.accelerator.synchronize()
    return state, kv_cache


CASES = [
    ("cutedsl", C4_MAIN),
    ("cutedsl", C128_MAIN),
    ("triton", C4_INDEXER),
    ("triton", C4_INDEXER_FP4),
    ("triton", C4_MAIN),
    ("triton", C128_MAIN),
]


@pytest.mark.parametrize("null_interior", [False, True])
@pytest.mark.parametrize(
    "backend,layout",
    CASES,
    ids=[
        f"{b}-{x.head_dim}-c{x.compress_ratio}{'-fp4' if x.use_fp4 else ''}"
        for b, x in CASES
    ],
)
def test_halo_matches_dense(backend: str, layout: _Layout, null_interior: bool):
    if layout.use_fp4 and torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("the MXFP4 indexer cache kernel needs sm_100 (E2M1 cvt)")
    case = _make_case(layout, _chunks(layout), null_interior)
    dense_state, dense_cache = _run(case, halo=False, backend=backend)
    halo_state, halo_cache = _run(case, halo=True, backend=backend)

    assert torch.count_nonzero(dense_cache) > 0
    assert torch.equal(halo_cache, dense_cache)
    # Every allocated state block holds what the dense path wrote; the null
    # block was never written.
    live = case.halo_table.unique()
    live = live[live != 0].long()
    assert torch.equal(halo_state[live], dense_state[live])
    assert torch.isnan(halo_state[0]).all()


def test_save_skips_null_block():
    layout = C4_INDEXER
    case = _make_case(layout, [(0, 40)], null_interior=True)
    state, _ = _run(case, halo=True, backend="triton")
    assert torch.isnan(state[0]).all()
    # The window tail was written.
    tail_block = case.halo_table[0, (40 - 1) // layout.state_block_size].item()
    assert tail_block != 0
    assert not torch.isnan(state[tail_block]).any()
