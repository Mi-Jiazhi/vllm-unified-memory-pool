# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.sample.sharded_spec_sample import (
    online_rejection_sample,
    sample_draft_logits_and_cache,
)
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata


def _make_sampling_metadata(
    temperature: torch.Tensor, all_greedy: bool, device: torch.device
) -> SamplingMetadata:
    num_reqs = temperature.shape[0]
    return SamplingMetadata(
        temperature=temperature,
        all_greedy=all_greedy,
        all_random=not all_greedy,
        top_p=None,
        top_k=None,
        min_p=None,
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.zeros(num_reqs, device=device),
        presence_penalties=torch.zeros(num_reqs, device=device),
        repetition_penalties=torch.ones(num_reqs, device=device),
        output_token_ids=[[] for _ in range(num_reqs)],
        spec_token_ids=[[] for _ in range(num_reqs)],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=SimpleNamespace(non_argmax_invariant=[], argmax_invariant=[]),
        thinking_budget_state_holder=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("batch_size", [1, 3, 17, 42])
def test_greedy_exact_match(batch_size: int) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(1234 + batch_size)
    vocab_size = 4096
    k = 2
    target_logits = torch.randn((batch_size * k, vocab_size), dtype=torch.bfloat16, device=device)
    bonus_logits = torch.randn((batch_size, vocab_size), dtype=torch.bfloat16, device=device)
    draft_logits = torch.randn((batch_size, k, vocab_size), dtype=torch.bfloat16, device=device)
    draft_token_ids = draft_logits.argmax(dim=-1).reshape(-1)
    bonus_token_ids = bonus_logits.argmax(dim=-1)
    cu_num_drafts = torch.arange(0, (batch_size + 1) * k, k, dtype=torch.int32, device=device)
    temp = torch.zeros((batch_size,), dtype=torch.float32, device=device)

    out_online = online_rejection_sample(
        target_logits=target_logits,
        draft_token_ids=draft_token_ids,
        cu_num_drafts=cu_num_drafts,
        bonus_token_ids=bonus_token_ids,
        temperature=temp,
        max_spec_len=k,
        draft_logits_buf=draft_logits,
        req_draft_row=torch.arange(batch_size, dtype=torch.int32, device=device),
    )

    # Reference greedy rejection
    target_argmax = target_logits.argmax(dim=-1).view(batch_size, k)
    draft_mat = draft_token_ids.view(batch_size, k)
    expected = torch.full((batch_size, k + 1), -1, dtype=torch.int32, device=device)
    for i in range(batch_size):
        acc = True
        for s in range(k):
            if draft_mat[i, s] == target_argmax[i, s]:
                expected[i, s] = draft_mat[i, s].to(torch.int32)
            else:
                expected[i, s] = target_argmax[i, s].to(torch.int32)
                acc = False
                break
        if acc:
            expected[i, k] = bonus_token_ids[i].to(torch.int32)

    assert torch.equal(out_online, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_mixed_handoff_and_cached_distribution() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    vocab_size = 16
    k = 1
    num_trials = 4000

    t_logits_1 = torch.tensor(
        [[2.0, 1.0, 0.5, -1.0] + [-5.0] * (vocab_size - 4)],
        dtype=torch.bfloat16,
        device=device,
    )
    d_logits_1 = torch.tensor(
        [[[0.5, 1.5, 1.0, 0.0] + [-5.0] * (vocab_size - 4)]],
        dtype=torch.bfloat16,
        device=device,
    )

    target_logits = t_logits_1.repeat(num_trials, 1)
    draft_buf = d_logits_1.repeat(num_trials // 2, 1, 1)
    # First half: cached draft logits; second half: newly handed-off (row=-1, one-hot)
    req_rows = torch.cat(
        [
            torch.arange(num_trials // 2, dtype=torch.int32, device=device),
            torch.full((num_trials // 2,), -1, dtype=torch.int32, device=device),
        ]
    )
    temp = torch.ones((num_trials,), dtype=torch.float32, device=device)
    draft_toks = sample_draft_logits_and_cache(
        d_logits_1.squeeze(1).repeat(num_trials, 1),
        temp,
        seed_offset=777,
    )
    bonus_toks = torch.zeros((num_trials,), dtype=torch.int64, device=device)
    cu_drafts = torch.arange(0, num_trials + 1, 1, dtype=torch.int32, device=device)

    out = online_rejection_sample(
        target_logits=target_logits,
        draft_token_ids=draft_toks,
        cu_num_drafts=cu_drafts,
        bonus_token_ids=bonus_toks,
        temperature=temp,
        max_spec_len=k,
        draft_logits_buf=draft_buf,
        req_draft_row=req_rows,
    )
    # Both cached and handoff (row=-1) must produce exact target marginal distribution
    p_target = torch.softmax(t_logits_1.float(), dim=-1)[0, :4].cpu()
    for sl in (slice(0, num_trials // 2), slice(num_trials // 2, num_trials)):
        sampled = out[sl, 0].cpu()
        counts = torch.bincount(sampled.clamp(min=0), minlength=vocab_size)[:4].float()
        emp = counts / counts.sum()
        max_diff = (emp - p_target).abs().max().item()
        assert max_diff < 0.03, f"Empirical distribution drifted: {emp} vs {p_target}"
