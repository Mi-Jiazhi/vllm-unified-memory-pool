# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for Unified KV split attention (local + remote + LSE merge).

The GPU tests use the real DSV4 FlashMLA call contract captured from a live
regression run (docs/design/deepseek-v4-csa-page16-kernel-audit.md section 9):
``q`` head_dim is 512 (not 576), the KV record is 584 B/token, and SWA
``indices`` may not be zero-width.
"""

import pytest
import torch

from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.split_attention import (
    UNSELECTED_SLOT,
    apply_attn_sink,
    assert_disjoint_cover,
    compact_selected_slots,
    merge_split_attention,
    split_selected_slots,
)


@pytest.fixture(autouse=True)
def _enable_disjoint_cover_assert(monkeypatch):
    monkeypatch.setattr(
        "vllm.v1.unified_kv.split_attention._ASSERT_DISJOINT_COVER", True
    )


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_split_attention_enabled_follows_partial_policy():
    # Split attention only pays off when some pages are remote.
    assert not UnifiedKVConfig(enabled=False).split_attention_enabled
    assert not UnifiedKVConfig(enabled=True, warm_policy="all").split_attention_enabled
    assert not UnifiedKVConfig(
        enabled=True,
        role="producer",
        warm_policy="score_topk",
    ).split_attention_enabled
    assert UnifiedKVConfig(
        enabled=True,
        role="consumer",
        warm_policy="score_topk",
        dry_run=True,
    ).split_attention_enabled


def test_remote_topk_width_is_fixed_and_validated():
    cfg = UnifiedKVConfig(enabled=True, warm_policy="score_topk", dry_run=True)
    # The width must not depend on the miss count, else the sched_meta assert
    # fires whenever the batch changes.
    assert cfg.remote_topk_width(512) == 512
    with pytest.raises(ValueError, match="index_topk must be positive"):
        cfg.remote_topk_width(0)


def test_split_selected_slots_partitions_exactly():
    slots = torch.tensor([[[5, 9, 3, UNSELECTED_SLOT]]], dtype=torch.int32)
    is_remote = torch.tensor([[[False, True, True, False]]])
    local, remote = split_selected_slots(slots, is_remote)

    assert local.tolist() == [[[5, UNSELECTED_SLOT, UNSELECTED_SLOT, UNSELECTED_SLOT]]]
    assert remote.tolist() == [[[UNSELECTED_SLOT, 9, 3, UNSELECTED_SLOT]]]
    # Width is preserved so the kernel's fixed-topk plan stays valid.
    assert local.shape == slots.shape and remote.shape == slots.shape
    assert_disjoint_cover(slots, local, remote)


def test_compact_selected_slots_preserves_rank_without_prefix_holes():
    slots = torch.tensor(
        [[5, UNSELECTED_SLOT, 3, UNSELECTED_SLOT, 9]], dtype=torch.int32
    )

    compacted, lengths = compact_selected_slots(slots)

    assert compacted.tolist() == [[5, 3, 9, UNSELECTED_SLOT, UNSELECTED_SLOT]]
    assert lengths.tolist() == [3]


def test_split_selected_slots_rejects_shape_mismatch():
    slots = torch.zeros((1, 1, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="must match selected_slots shape"):
        split_selected_slots(slots, torch.zeros((1, 1, 3), dtype=torch.bool))


def test_assert_disjoint_cover_catches_double_count():
    slots = torch.tensor([[[5, 9]]], dtype=torch.int32)
    # 5 present in both sets -> would be attended twice.
    local = torch.tensor([[[5, UNSELECTED_SLOT]]], dtype=torch.int32)
    remote = torch.tensor([[[5, 9]]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="double-count"):
        assert_disjoint_cover(slots, local, remote)


def test_assert_disjoint_cover_catches_dropped_page():
    slots = torch.tensor([[[5, 9]]], dtype=torch.int32)
    local = torch.tensor([[[5, UNSELECTED_SLOT]]], dtype=torch.int32)
    remote = torch.tensor([[[UNSELECTED_SLOT, UNSELECTED_SLOT]]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="does not cover"):
        assert_disjoint_cover(slots, local, remote)


def _ref_attention(q, k, v, scale):
    """float64 reference softmax attention. q:[h,dqk] k:[n,dqk] v:[n,dv]."""
    logits = (q.double() @ k.double().T) * scale
    m = logits.max(dim=-1, keepdim=True).values
    p = (logits - m).exp()
    denom = p.sum(dim=-1, keepdim=True)
    return (p / denom) @ v.double(), m.squeeze(-1) + denom.squeeze(-1).log()


def _rel_err(a, b):
    a64, b64 = a.double(), b.double()
    return ((a64 - b64).abs().max() / a64.abs().max().clamp(min=1e-9)).item()


@pytest.mark.parametrize("s_q", [1, 4])
def test_merge_matches_single_pass_reference(s_q):
    """LSE merge of two disjoint passes == one pass over the union."""
    torch.manual_seed(0)
    b, h, d_qk, d_v, n_l, n_r = 1, 8, 64, 32, 20, 12
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        pytest.skip("merge_attn_states requires CUDA")

    q = torch.randn((b, s_q, h, d_qk), dtype=torch.bfloat16, device=dev)
    k = torch.randn((n_l + n_r, d_qk), dtype=torch.bfloat16, device=dev)
    v = torch.randn((n_l + n_r, d_v), dtype=torch.bfloat16, device=dev)
    scale = d_qk**-0.5

    lo = torch.empty((b, s_q, h, d_v), dtype=torch.bfloat16, device=dev)
    ro = torch.empty_like(lo)
    ll = torch.empty((b, h, s_q), dtype=torch.float32, device=dev)
    rl = torch.empty_like(ll)
    ref = torch.empty((b, s_q, h, d_v), dtype=torch.float64, device=dev)

    for t in range(s_q):
        a, e = _ref_attention(q[0, t], k[:n_l], v[:n_l], scale)
        lo[0, t], ll[0, :, t] = a.to(torch.bfloat16), e.float()
        a, e = _ref_attention(q[0, t], k[n_l:], v[n_l:], scale)
        ro[0, t], rl[0, :, t] = a.to(torch.bfloat16), e.float()
        ref[0, t], _ = _ref_attention(q[0, t], k, v, scale)

    merged, merged_lse = merge_split_attention(lo, ll, ro, rl)
    assert merged.shape == lo.shape
    assert merged_lse.shape == ll.shape
    # bf16 output tensors bound the achievable error.
    assert _rel_err(ref, merged) < 2e-2


def test_merge_rejects_transposed_lse():
    """The (b,h,s_q) vs (h,tokens) mapping must be explicit, not guessed."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    b, s_q, h, d = 1, 4, 8, 32
    out = torch.zeros((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    good = torch.zeros((b, h, s_q), dtype=torch.float32, device="cuda")
    bad = torch.zeros((b, s_q, h), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="FlashMLA returns"):
        merge_split_attention(out, bad, out, good)


def test_merge_handles_empty_remote_set():
    """A row with no remote pages must reduce to the local result."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    b, s_q, h, d = 1, 1, 8, 32
    lo = torch.randn((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    ll = torch.zeros((b, h, s_q), dtype=torch.float32, device="cuda")
    ro = torch.zeros_like(lo)
    rl = torch.full((b, h, s_q), float("-inf"), dtype=torch.float32, device="cuda")

    merged, _ = merge_split_attention(lo, ll, ro, rl)
    assert torch.isfinite(merged).all()
    assert _rel_err(lo, merged) < 1e-6


def test_merge_handles_both_sets_empty():
    """Both passes empty must not leak NaN into the output."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    b, s_q, h, d = 1, 1, 8, 32
    z = torch.zeros((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    ninf = torch.full((b, h, s_q), float("-inf"), dtype=torch.float32, device="cuda")
    merged, _ = merge_split_attention(z, ninf, z, ninf)
    assert torch.isfinite(merged).all()


def test_apply_attn_sink_once_vs_twice():
    """Applying the sink per-pass compounds; applying it after merge does not."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    b, s_q, h, d = 1, 1, 8, 32
    out = torch.randn((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    # Sink comparable to the LSE magnitude, otherwise sigmoid saturates near 1
    # and a double application hides inside bf16 noise.
    lse = torch.full((b, h, s_q), 4.0, dtype=torch.float32, device="cuda")
    sink = torch.full((h,), 4.0, dtype=torch.float32, device="cuda")

    once = apply_attn_sink(out, lse, sink)
    twice = apply_attn_sink(once, lse, sink)
    # sigmoid(0) == 0.5, so one application halves and two quarter it.
    assert _rel_err(out.double() * 0.5, once) < 2e-2
    assert _rel_err(once, twice) > 0.4


def test_apply_attn_sink_neg_inf_is_noop():
    """attn_sink is -inf before weight loading; that must change nothing."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    b, s_q, h, d = 1, 1, 8, 32
    out = torch.randn((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    lse = torch.zeros((b, h, s_q), dtype=torch.float32, device="cuda")
    sink = torch.full((h,), float("-inf"), dtype=torch.float32, device="cuda")
    assert torch.equal(apply_attn_sink(out, lse, sink), out)


def test_apply_attn_sink_none_is_noop():
    b, s_q, h, d = 1, 1, 8, 32
    out = torch.randn((b, s_q, h, d))
    lse = torch.zeros((b, h, s_q))
    assert apply_attn_sink(out, lse, None) is out


def _staged_decoder(monkeypatch):
    """A sparse MLA split decoder whose two halves are recorded, not run."""
    from types import SimpleNamespace

    from vllm.v1.unified_kv.sparse_mla_split import SparseMLAUnifiedKVDecoder

    decoder = SparseMLAUnifiedKVDecoder("model.layers.3.self_attn.attn", 1.0, 64)
    calls = []

    def begin(num_tokens, kv_cache, *args):
        ukv = args[-1]
        calls.append(("begin", num_tokens, ukv))
        if getattr(ukv, "faults", False):
            return None
        return SimpleNamespace(
            ukv=ukv,
            prepared=ukv,
            provider=None,
            async_pipeline=None,
            bg_copy_worker=None,
        )

    monkeypatch.setattr(decoder, "_begin", begin)
    monkeypatch.setattr(
        decoder,
        "_finish",
        lambda q, fetch, io=None: calls.append(("finish", fetch.ukv)),
    )
    monkeypatch.setattr(
        decoder, "_abandon", lambda prepared, *_: calls.append(("abandon", prepared))
    )
    return decoder, calls


def _decode_args(ukv, kv_cache):
    return (kv_cache, None, None, None, 64, ukv)


def test_split_forward_resumes_the_fetch_begun_for_its_step(monkeypatch):
    from types import SimpleNamespace

    decoder, calls = _staged_decoder(monkeypatch)
    ukv, kv_cache = SimpleNamespace(), torch.empty(1)
    decoder.begin(2, *_decode_args(ukv, kv_cache))
    decoder.forward(torch.empty(2, 4, 8), *_decode_args(ukv, kv_cache))
    assert calls == [("begin", 2, ukv), ("finish", ukv)]
    assert decoder._begun is None


def test_split_forward_drops_a_fetch_begun_for_other_metadata(monkeypatch):
    from types import SimpleNamespace

    decoder, calls = _staged_decoder(monkeypatch)
    stale, ukv, kv_cache = SimpleNamespace(), SimpleNamespace(), torch.empty(1)
    decoder.begin(2, *_decode_args(stale, kv_cache))
    decoder.forward(torch.empty(3, 4, 8), *_decode_args(ukv, kv_cache))
    # The stale fetch still owned staging; the step's own fetch runs inline.
    assert calls == [
        ("begin", 2, stale),
        ("abandon", stale),
        ("begin", 3, ukv),
        ("finish", ukv),
    ]


def test_split_forward_returns_none_after_a_faulted_begin(monkeypatch):
    from types import SimpleNamespace

    decoder, calls = _staged_decoder(monkeypatch)
    ukv, kv_cache = SimpleNamespace(faults=True), torch.empty(1)
    decoder.begin(2, *_decode_args(ukv, kv_cache))
    assert decoder.forward(torch.empty(2, 4, 8), *_decode_args(ukv, kv_cache)) is None
    assert calls == [("begin", 2, ukv)]
