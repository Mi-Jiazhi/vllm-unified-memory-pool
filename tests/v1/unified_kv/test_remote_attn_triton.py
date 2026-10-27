# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused Triton remote pass + LSE merge of the sparse MLA split decode.

Checked against a float reference (dequantize, softmax attention, merge) and
against the path it replaces (FlashMLA remote pass + fused_merge_and_sink).
"""

import pytest
import torch

from vllm.v1.unified_kv import remote_attn_triton as rat

PAGE = 64
HEADS = 32
PADDED_HEADS = 64
TOPK = 2048
SCALE = 576**-0.5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="fp8_ds_mla staging needs SM90",
)


def make_cache(pages: int, generator: torch.Generator) -> torch.Tensor:
    """fp8_ds_mla pages: 512 fp8 NoPE, 4 fp32 scales, 64 bf16 RoPE."""
    cache = torch.empty((pages, PAGE, 656), dtype=torch.uint8, device="cuda")
    nope = torch.randn((pages, PAGE, 512), generator=generator, device="cuda")
    cache[..., :512] = (nope * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.rand((pages, PAGE, 4), generator=generator, device="cuda")
    cache[..., 512:528] = (scales * 0.08 + 0.01).view(torch.uint8)
    rope = torch.randn((pages, PAGE, 64), generator=generator, device="cuda")
    cache[..., 528:] = (rope * 0.1).to(torch.bfloat16).view(torch.uint8)
    return cache


class Case:
    def __init__(self, lens: list[int], seed: int = 0, padding: int = 0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        rows = len(lens) + padding
        self.lens = list(lens) + [0] * padding
        self.staging = make_cache(max(64, rows * TOPK // PAGE + 8), g)
        self.q = (
            torch.randn((rows, 1, PADDED_HEADS, 576), generator=g, device="cuda") * 0.3
        ).to(torch.bfloat16)
        self.q[:, :, HEADS:] = 0
        self.indices = torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device="cuda")
        slots = self.staging.shape[0] * PAGE
        for row, n in enumerate(self.lens):
            pick = torch.randperm(slots, generator=g, device="cuda")[:n]
            self.indices[row, 0, :n] = pick.to(torch.int32)
        self.remote_lens = torch.tensor(self.lens, dtype=torch.int32, device="cuda")
        self.local_out = (
            torch.randn((rows, 1, PADDED_HEADS, 512), generator=g, device="cuda") * 0.2
        ).to(torch.bfloat16)
        self.local_lse = (
            torch.randn((rows, PADDED_HEADS, 1), generator=g, device="cuda") + 4.0
        )
        if padding:
            # Padding rows attended nothing locally either.
            self.local_lse[len(lens) :] = float("inf")
        self.out = torch.full_like(self.local_out, 7.0)

    def run(self, config=None) -> torch.Tensor:
        rat.remote_attn_merge(
            self.q,
            self.staging,
            self.indices,
            self.remote_lens,
            self.local_out,
            self.local_lse,
            self.out,
            SCALE,
            HEADS,
            config,
        )
        return self.out

    def reference(self) -> torch.Tensor:
        out = self.local_out.float().clone()
        flat = self.staging.view(-1, 656)
        for row, n in enumerate(self.lens):
            ll = self.local_lse[row, :HEADS, 0].clone()
            ll[ll.isinf()] = float("-inf")
            lo = self.local_out[row, 0, :HEADS].float()
            if n == 0:
                lse_r = torch.full_like(ll, float("-inf"))
                o_r = torch.zeros_like(lo)
            else:
                tokens = flat[self.indices[row, 0, :n].long()]
                nope = tokens[:, :512].view(torch.float8_e4m3fn).float()
                scales = tokens[:, 512:528].contiguous().view(torch.float32)
                k = (nope.view(n, 4, 128) * scales[:, :, None]).view(n, 512)
                rope = tokens[:, 528:].contiguous().view(torch.bfloat16).float()
                q = self.q[row, 0, :HEADS].float()
                s = (q[:, :512] @ k.T + q[:, 512:] @ rope.T) * SCALE
                lse_r = torch.logsumexp(s, dim=1)
                o_r = torch.softmax(s, dim=1) @ k
            top = torch.maximum(ll, lse_r)
            if bool(torch.isinf(top).all()):
                continue
            w_l = torch.exp(ll - top)
            w_r = torch.exp(lse_r - top)
            merged = (lo * w_l[:, None] + o_r * w_r[:, None]) / (w_l + w_r)[:, None]
            both = torch.isinf(top)
            out[row, 0, :HEADS] = torch.where(both[:, None], lo, merged)
        return out


def assert_close_to_reference(case: Case, out: torch.Tensor) -> None:
    want = case.reference()[:, :, :HEADS]
    got = out[:, :, :HEADS].float()
    torch.testing.assert_close(got, want, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("remote", [0, 1, 31, 32, 92, 500, 2048])
def test_matches_reference(remote):
    case = Case([remote] * 6)
    assert_close_to_reference(case, case.run())


def test_mixed_rows_and_padding():
    case = Case([0, 3, 92, 64, 65, 700, 1, 128], seed=1, padding=3)
    out = case.run()
    assert_close_to_reference(case, out)
    # Padding heads are never written.
    assert torch.all(out[:, :, HEADS:] == 7.0)


@pytest.mark.parametrize(
    "config",
    [
        rat.RemoteAttnConfig(16, 64, 1, 8, 1),
        rat.RemoteAttnConfig(16, 64, 2, 8, 1),
        rat.RemoteAttnConfig(16, 32, 8, 4, 2),
        rat.RemoteAttnConfig(32, 64, 4, 8, 1),
    ],
)
def test_split_configs_agree(config):
    case = Case([5, 92, 300, 2048], seed=2)
    out = case.run(config).clone()
    assert_close_to_reference(case, out)
    # The arrival counters are back at zero: a second launch is identical.
    assert torch.equal(case.run(config), out)


def test_matches_flashmla_and_merge():
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_with_kvcache,
        get_mla_metadata,
    )
    from vllm.v1.unified_kv.split_attention import fused_merge_and_sink

    case = Case([92] * 15 + [0], seed=3)
    meta = get_mla_metadata()[0]

    def attend(cache, indices, lens=None):
        return flash_mla_with_kvcache(
            q=case.q,
            k_cache=cache.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=meta,
            is_fp8_kvcache=True,
            indices=indices,
            softmax_scale=SCALE,
            topk_length=lens,
        )

    # The local pass covers the rest of the selection, as in the decoder;
    # the shared schedule is planned at full width first.
    kv = make_cache(400, torch.Generator(device="cuda").manual_seed(9))
    rows = case.q.shape[0]
    local_idx = (
        torch.stack(
            [torch.randperm(400 * PAGE, device="cuda")[:TOPK] for _ in range(rows)]
        )
        .to(torch.int32)
        .view(rows, 1, TOPK)
    )
    attend(kv, local_idx)
    local_lens = TOPK - case.remote_lens
    local_out, local_lse = attend(kv, local_idx, local_lens)
    case.local_out.copy_(local_out)
    case.local_lse.copy_(local_lse)
    remote_out, remote_lse = flash_mla_with_kvcache(
        q=case.q,
        k_cache=case.staging.unsqueeze(-2),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=meta,
        is_fp8_kvcache=True,
        indices=case.indices,
        softmax_scale=SCALE,
        topk_length=case.remote_lens,
    )
    want = fused_merge_and_sink(
        case.local_out, case.local_lse, remote_out, remote_lse, None
    )
    got = case.run()
    diff = (got[:, :, :HEADS].float() - want[:, :, :HEADS].float()).abs().max()
    assert diff <= 1e-3, f"max |diff| {diff:.2e}"
    # An empty row is the local result, as the merge leaves it.
    assert torch.equal(got[15, :, :HEADS], want[15, :, :HEADS])


def test_graph_replay_matches_eager_across_layouts():
    small = Case([92] * 4, seed=4)
    large = Case([92, 7, 400] * 8, seed=5)
    eager = {id(c): c.run().clone() for c in (small, large)}
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for case in (small, large):
            case.run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                case.run()
            graphs[id(case)] = graph
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        for case in (small, large):
            case.out.fill_(0)
            graphs[id(case)].replay()
            torch.accelerator.synchronize()
            assert torch.equal(case.out[:, :, :HEADS], eager[id(case)][:, :, :HEADS])
