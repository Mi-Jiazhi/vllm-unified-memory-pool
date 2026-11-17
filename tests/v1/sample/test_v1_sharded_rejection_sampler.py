# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sharded_spec_sample import (
    all_to_all_vocab_logits,
    online_rejection_sample,
    sample_draft_logits_and_cache,
)
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


def _make_sampling_metadata(
    temperature: torch.Tensor, all_greedy: bool, device: torch.device
) -> SamplingMetadata:
    num_reqs = temperature.shape[0]
    fake_vcfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=128)
    )
    min_tok_proc = MinTokensLogitsProcessor(fake_vcfg, device, False)
    bias_proc = LogitBiasLogitsProcessor(fake_vcfg, device, False)
    min_p_proc = MinPLogitsProcessor(fake_vcfg, device, False)
    return SamplingMetadata(
        temperature=temperature,
        all_greedy=all_greedy,
        all_random=not all_greedy,
        top_p=None,
        top_k=None,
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
        logitsprocs=SimpleNamespace(
            non_argmax_invariant=[min_tok_proc, bias_proc],
            argmax_invariant=[min_p_proc],
        ),
        thinking_budget_state_holder=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_can_use_sharded_with_builtin_logitsprocs() -> None:
    device = torch.device("cuda:0")
    sm = _make_sampling_metadata(torch.ones(4, device=device), False, device)
    assert GPUModelRunner._can_use_sharded_spec_sample(sm) is True
    # Activating min_tokens disables sharded fast path safely
    sm.logitsprocs.non_argmax_invariant[0].min_toks[0] = (10, [], {1})
    assert GPUModelRunner._can_use_sharded_spec_sample(sm) is False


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
    p_target = torch.softmax(t_logits_1.float(), dim=-1)[0, :4].cpu()
    for sl in (slice(0, num_trials // 2), slice(num_trials // 2, num_trials)):
        sampled = out[sl, 0].cpu()
        counts = torch.bincount(sampled.clamp(min=0), minlength=vocab_size)[:4].float()
        emp = counts / counts.sum()
        max_diff = (emp - p_target).abs().max().item()
        assert max_diff < 0.03, f"Empirical distribution drifted: {emp} vs {p_target}"


def _tp4_worker(rank: int, port: int, out_dict) -> None:
    os.environ["UNIFIED_KV_CONSERVE_POOL"] = "0"
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    vcfg = VllmConfig()
    with set_current_vllm_config(vcfg):
        init_distributed_environment(
            world_size=4,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        initialize_model_parallel(4, 1)

        vocab_size = 129280
        v_shard = vocab_size // 4
        k = 2
        rank_outs = {}
        for B in (1, 3, 17, 42):
            torch.manual_seed(900 + B)
            full_logits = torch.randn(((k + 1) * B, vocab_size), dtype=torch.bfloat16, device=device)
            owners = [i % 4 for i in range(B)]
            by_rank = [[i for i, ow in enumerate(owners) if ow == r] for r in range(4)]
            sorted_rows = []
            splits = []
            for r in range(4):
                for i in by_rank[r]:
                    sorted_rows.extend([3 * i, 3 * i + 1, 3 * i + 2])
                splits.append(3 * len(by_rank[r]))
            sorted_t = torch.tensor(sorted_rows, dtype=torch.int64, device=device)
            local_shard = full_logits[sorted_t, rank * v_shard : (rank + 1) * v_shard]
            local_full = all_to_all_vocab_logits(local_shard, splits, vocab_size)

            local_reqs = by_rank[rank]
            n_loc = len(local_reqs)
            max_loc = max(1, max(len(g) for g in by_rank))
            padded = torch.full((max_loc, k + 1), -1, dtype=torch.int32, device=device)
            if n_loc > 0:
                t_idx = torch.tensor(
                    [off for j in range(n_loc) for off in (3 * j, 3 * j + 1)],
                    dtype=torch.int64,
                    device=device,
                )
                b_idx = torch.tensor([3 * j + 2 for j in range(n_loc)], dtype=torch.int64, device=device)
                d_buf = torch.randn((max_loc, k, vocab_size), dtype=torch.bfloat16, device=device)
                # Mix cached (even req) and handoff row=-1 (odd req)
                rows_t = torch.tensor(
                    [j if (local_reqs[j] % 2 == 0) else -1 for j in range(n_loc)],
                    dtype=torch.int32,
                    device=device,
                )
                # Mix greedy (0.0) and random (0.6)
                temps = torch.tensor(
                    [0.0 if (local_reqs[j] % 3 == 0) else 0.6 for j in range(n_loc)],
                    dtype=torch.float32,
                    device=device,
                )
                d_toks = torch.randint(0, vocab_size, (n_loc * k,), dtype=torch.int64, device=device)
                b_toks = local_full[b_idx].argmax(dim=-1)
                cu_d = torch.arange(0, (n_loc + 1) * k, k, dtype=torch.int32, device=device)
                torch.manual_seed(5000 + rank * 17 + B)
                loc_out = online_rejection_sample(
                    target_logits=local_full[t_idx],
                    draft_token_ids=d_toks,
                    cu_num_drafts=cu_d,
                    bonus_token_ids=b_toks,
                    temperature=temps,
                    max_spec_len=k,
                    draft_logits_buf=d_buf,
                    req_draft_row=rows_t,
                )
                padded[:n_loc] = loc_out

            gathered = tensor_model_parallel_all_gather(padded, dim=0)
            gather_pos = [0] * B
            for r in range(4):
                for kp, orig_i in enumerate(by_rank[r]):
                    gather_pos[orig_i] = r * max_loc + kp
            final_out = gathered[torch.tensor(gather_pos, dtype=torch.int64, device=device)]
            rank_outs[B] = final_out.cpu()
        out_dict[rank] = rank_outs


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for TP=4 test")
def test_tp4_mixed_batch_rank_agreement() -> None:
    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    out_dict = mgr.dict()
    mp.spawn(_tp4_worker, args=(29945, out_dict), nprocs=4, join=True)
    for B in (1, 3, 17, 42):
        ref = out_dict[0][B]
        assert ref.shape == (B, 3)
        for r in (1, 2, 3):
            assert torch.equal(ref, out_dict[r][B]), f"Mismatch on rank {r} for B={B}"
