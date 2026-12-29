# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashMLA V3.2 sparse decode with extra KV (the single-pass split decode).

One launch attends a row's local tokens (paged KV cache) and its fetched
tokens (staging cache, ``extra_k_cache``) under one softmax, waiting for the
fetch in-kernel before the first fetched block. Checked against a float
reference over the union of both token sets and against the two-pass path it
replaces (local pass, remote pass, fused_merge_and_sink).
"""

import pytest
import torch

PAGE = 64
TOPK = 2048
SCALE = 576**-0.5
REAL_HEADS = 32
TIMEOUT_CODE = 10

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the V3.2 extra-KV decode is sm90 only",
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


def pick(rows, lens, slots, generator):
    """Left-compacted [rows, 1, TOPK] indices, ``lens[r]`` valid, -1 after."""
    out = torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device="cuda")
    for row, n in enumerate(lens):
        chosen = torch.randperm(slots, generator=generator, device="cuda")[:n]
        out[row, 0, :n] = chosen.to(torch.int32)
    return out


def dequant(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = tokens.shape[0]
    nope = tokens[:, :512].view(torch.float8_e4m3fn).float()
    scales = tokens[:, 512:528].contiguous().view(torch.float32)
    k = (nope.view(n, 4, 128) * scales[:, :, None]).view(n, 512)
    rope = tokens[:, 528:].contiguous().view(torch.bfloat16).float()
    return k, rope


class Case:
    """A batch whose rows select ``local_lens[r]`` tokens of the KV cache and
    ``remote_lens[r]`` of the staging cache (the fetched ones)."""

    def __init__(self, remote_lens, local_lens=None, heads=64, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        rows = len(remote_lens)
        self.rows, self.heads = rows, heads
        self.remote_lens_list = list(remote_lens)
        self.local_lens_list = (
            [TOPK - n for n in remote_lens] if local_lens is None else list(local_lens)
        )
        self.kv = make_cache(24000 // PAGE + 8, g)
        self.staging = make_cache(max(64, rows * TOPK // PAGE // 8 + 8), g)
        self.q = (
            torch.randn((rows, 1, heads, 576), generator=g, device="cuda") * 0.3
        ).to(torch.bfloat16)
        if heads == 64:
            self.q[:, :, REAL_HEADS:] = 0
        self.local_idx = pick(rows, self.local_lens_list, self.kv.shape[0] * PAGE, g)
        self.remote_idx = pick(
            rows, self.remote_lens_list, self.staging.shape[0] * PAGE, g
        )
        i32 = dict(dtype=torch.int32, device="cuda")
        self.local_lens = torch.tensor(self.local_lens_list, **i32)
        self.remote_lens = torch.tensor(self.remote_lens_list, **i32)
        # [0] target, [1] counter, [2] fault
        self.words = torch.zeros(4, **i32)
        from vllm.v1.attention.ops.flashmla import get_mla_metadata

        self.single_meta = get_mla_metadata()[0]
        self.two_pass_meta = get_mla_metadata()[0]

    def wait_spec(self, timeout_iters=0):
        base = self.words.data_ptr()
        return (base + 4, base, base + 8, timeout_iters, TIMEOUT_CODE)

    def single(self, out=None, wait=True, timeout_iters=0):
        from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache

        meta = self.single_meta
        return flash_mla_with_kvcache(
            q=self.q,
            k_cache=self.kv.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=meta,
            is_fp8_kvcache=True,
            indices=self.local_idx,
            softmax_scale=SCALE,
            # As the split decode: the first call plans at full width.
            topk_length=self.local_lens if meta.have_initialized else None,
            extra_k_cache=self.staging.unsqueeze(-2),
            extra_indices_in_kvcache=self.remote_idx,
            extra_topk_length=self.remote_lens,
            out=out,
            extra_kv_wait=self.wait_spec(timeout_iters) if wait else None,
        )

    def two_pass(self):
        from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache
        from vllm.v1.unified_kv.split_attention import fused_merge_and_sink

        meta = self.two_pass_meta

        def attend(cache, indices, lens):
            return flash_mla_with_kvcache(
                q=self.q,
                k_cache=cache.unsqueeze(-2),
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=meta,
                is_fp8_kvcache=True,
                indices=indices,
                softmax_scale=SCALE,
                topk_length=lens if meta.have_initialized else None,
            )

        if not meta.have_initialized:
            attend(self.kv, self.local_idx, self.local_lens)
        local = attend(self.kv, self.local_idx, self.local_lens)
        remote = attend(self.staging, self.remote_idx, self.remote_lens)
        return fused_merge_and_sink(*local, *remote, None)

    def reference(self, staging=None):
        """Float (out, lse) over the union of both token sets; lse +inf and a
        zero output for a row that attends nothing (FlashMLA's convention)."""
        staging = self.staging if staging is None else staging
        kv_flat, st_flat = self.kv.view(-1, 656), staging.view(-1, 656)
        out = torch.zeros((self.rows, 1, self.heads, 512), device="cuda")
        lse = torch.full((self.rows, self.heads), float("inf"), device="cuda")
        for row in range(self.rows):
            nl, nr = self.local_lens_list[row], self.remote_lens_list[row]
            tokens = torch.cat(
                [
                    kv_flat[self.local_idx[row, 0, :nl].long()],
                    st_flat[self.remote_idx[row, 0, :nr].long()],
                ]
            )
            if tokens.shape[0] == 0:
                continue
            k, rope = dequant(tokens)
            q = self.q[row, 0].float()
            s = (q[:, :512] @ k.T + q[:, 512:] @ rope.T) * SCALE
            lse[row] = torch.logsumexp(s, dim=1)
            out[row, 0] = torch.softmax(s, dim=1) @ k
        return out, lse


def heads_of(case: Case) -> int:
    return REAL_HEADS if case.heads == 64 else case.heads


def rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    """Largest error of an output vector relative to its own scale (bf16
    rounding is about 2**-9 of it)."""
    scale = want.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    return ((got.float() - want.float()).abs() / scale).max().item()


def assert_matches_reference(case: Case, out, lse, staging=None):
    h = heads_of(case)
    want_out, want_lse = case.reference(staging)
    err = rel_err(out[:, :, :h], want_out[:, :, :h])
    assert err <= 1e-2, f"relative error {err:.2e}"
    got_lse = lse[:, :h, 0]
    finite = torch.isfinite(want_lse[:, :h])
    assert torch.equal(torch.isinf(got_lse), ~finite)
    torch.testing.assert_close(
        got_lse[finite], want_lse[:, :h][finite], atol=1e-3, rtol=1e-4
    )


def ready(case: Case) -> Case:
    """The fetch has landed: counter == target."""
    case.words[0] = 41
    case.words[1] = 41
    return case


SHAPES = {
    "uniform92": [92] * 16,
    "skewed": [800] + [45] * 15,
    "zeros_mixed": [0, 3, 92, 0, 64, 65, 700, 1, 128, 0, 0, 2048],
    "no_remote": [0] * 8,
    "bs1": [300],
    "bs4": [5, 1000, 64, 0],
    "bs64": [92] * 63 + [1500],
}


@pytest.mark.parametrize("shape", list(SHAPES))
def test_matches_reference(shape):
    case = ready(Case(SHAPES[shape], seed=len(shape)))
    case.single()  # plans the full-width schedule
    out, lse = case.single()
    assert_matches_reference(case, out, lse)


def test_rows_without_local_tokens_and_padding():
    remote = [2048, 0, 92, 0]
    local = [0, 0, 1956, 2048]
    case = ready(Case(remote, local, seed=11))
    case.single()
    out, lse = case.single()
    assert_matches_reference(case, out, lse)
    # The row with no token at all keeps FlashMLA's empty-row output.
    assert torch.all(out[1] == 0)


def test_heads_128():
    case = ready(Case([92] * 6 + [900, 0], heads=128, seed=12))
    case.single()
    out, lse = case.single()
    assert_matches_reference(case, out, lse)


@pytest.mark.parametrize("shape", ["uniform92", "skewed", "zeros_mixed"])
def test_matches_two_pass(shape):
    case = ready(Case(SHAPES[shape], seed=21))
    case.single()
    out, _ = case.single()
    want = case.two_pass()
    h = REAL_HEADS
    err = rel_err(out[:, :, :h], want[:, :, :h])
    assert err <= 1e-2, f"relative error {err:.2e}"


def test_deterministic_and_out_buffer():
    case = ready(Case(SHAPES["skewed"], seed=31))
    case.single()
    first, _ = case.single()
    buf = torch.full_like(first, 3.0)
    second, _ = case.single(out=buf)
    assert second.data_ptr() == buf.data_ptr()
    assert torch.equal(first, second)


def test_without_wait_words():
    case = Case(SHAPES["bs4"], seed=32)
    case.single(wait=False)
    out, lse = case.single(wait=False)
    assert_matches_reference(case, out, lse)


def _late_fetch(case: Case, landed: torch.Tensor, sleep_cycles: int):
    """On a side stream: sleep, then land the staging bytes and bump the
    counter, both through the copy engine (no SM needed while the decode
    kernel spins). The caller launches the decode on another non-default
    stream, so nothing orders it behind this."""
    pinned = landed.cpu().pin_memory()
    counter = torch.tensor([case.words[0].item()], dtype=torch.int32).pin_memory()
    # Lazy module loading synchronizes the device: load the sleep first.
    torch.cuda._sleep(1)
    torch.accelerator.synchronize()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        torch.cuda._sleep(sleep_cycles)
        case.staging.copy_(pinned, non_blocking=True)
        case.words[1:2].copy_(counter, non_blocking=True)
    return side


# Fetch-heavy rows, so attending zeros instead of the fetched bytes shows.
LATE_SHAPE = [1500] * 6 + [900, 0]


def assert_reads_landed_bytes(case: Case, out, lse, landed):
    h = REAL_HEADS
    want_landed, _ = case.reference(landed)
    want_zero, _ = case.reference(torch.zeros_like(landed))
    assert rel_err(want_zero[:, :, :h], want_landed[:, :, :h]) > 0.2
    assert_matches_reference(case, out, lse, staging=landed)


def test_waits_for_the_fetch():
    case = Case(LATE_SHAPE, seed=41)
    landed = case.staging.clone()
    ready(case)
    case.single()
    torch.accelerator.synchronize()
    # The bytes have not landed: the counter trails the target.
    case.staging.zero_()
    case.words[0] = 1000
    case.words[1] = 999
    torch.accelerator.synchronize()
    side = _late_fetch(case, landed, 20_000_000)
    with torch.cuda.stream(torch.cuda.Stream()):
        out, lse = case.single()
    torch.accelerator.synchronize()
    side.synchronize()
    assert int(case.words[2]) == 0
    assert_reads_landed_bytes(case, out, lse, landed)


def test_counter_wraps():
    case = Case([92] * 4, seed=42)
    case.words[0] = -2  # 0xFFFFFFFE
    case.words[1] = 1  # completions wrapped past the target
    case.single()
    out, lse = case.single()
    assert_matches_reference(case, out, lse)


def test_fault_stops_the_wait():
    case = Case([92] * 4, seed=43)
    case.words[0] = 10
    case.words[1] = 0
    case.words[2] = 7
    case.single()
    case.single()
    torch.accelerator.synchronize()
    assert int(case.words[2]) == 7


def test_timeout_raises_the_fault_word():
    case = Case([92] * 4, seed=44)
    case.words[0] = 10
    case.words[1] = 0
    case.single(timeout_iters=1000)
    torch.accelerator.synchronize()
    assert int(case.words[2]) == TIMEOUT_CODE


def test_no_remote_rows_never_wait():
    case = Case([0] * 8, seed=45)
    case.words[0] = 10
    case.words[1] = 0
    case.single(timeout_iters=1000)
    out, lse = case.single(timeout_iters=1000)
    torch.accelerator.synchronize()
    assert int(case.words[2]) == 0
    assert_matches_reference(case, out, lse)


def test_graph_replay_waits_on_the_words_at_replay():
    case = ready(Case(LATE_SHAPE, seed=51))
    case.single()
    out = torch.empty((case.rows, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        case.single(out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            case.single(out=out)
    torch.cuda.current_stream().wait_stream(stream)
    torch.accelerator.synchronize()
    g = torch.Generator(device="cuda").manual_seed(52)
    for round_ in range(3):
        landed = make_cache(case.staging.shape[0], g)
        case.staging.zero_()
        case.words[0] = 2000 + round_
        case.words[1] = 1999 + round_
        torch.accelerator.synchronize()
        side = _late_fetch(case, landed, 10_000_000)
        with torch.cuda.stream(stream):
            graph.replay()
        torch.accelerator.synchronize()
        side.synchronize()
        assert_reads_landed_bytes(case, out, case.single()[1], landed)


def test_zero_block_planned_item_before_extra_item_graph_replay():
    # Batch size > num_sm_parts/2 (e.g. 40 on 78-SM H20) creates partitions whose
    # end_req_idx scales down to 0 planned blocks under is_full_width_plan while
    # still transitioning to an extra item; all warps of warpgroup 0 must exit
    # bar_q.wait() before warp 0 re-arms bar_q for the extra item.
    case = ready(Case([348] * 40, seed=53))
    out = torch.empty((case.rows, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        case.single(out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            case.single(out=out)
    torch.cuda.current_stream().wait_stream(stream)
    torch.accelerator.synchronize()
    with torch.cuda.stream(stream):
        for _ in range(300):
            graph.replay()
    torch.accelerator.synchronize()
    assert_matches_reference(case, out, case.single()[1])

