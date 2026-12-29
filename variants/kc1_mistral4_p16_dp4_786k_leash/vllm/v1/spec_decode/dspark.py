# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V1 DSpark proposer: parallel block drafting + sequential Markov head."""

from bisect import bisect_left
from dataclasses import replace
import os

import torch
import torch.nn as nn
from typing_extensions import override

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.spec_decode.dflash import DFlashProposer
from vllm.v1.spec_decode.utils import PADDING_SLOT_ID

logger = init_logger(__name__)

_DEFAULT_DSPARK_CG_REQ_SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


class DSparkProposer(DFlashProposer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        runner=None,
    ):
        assert vllm_config.speculative_config is not None
        assert vllm_config.speculative_config.method == "dspark"
        super().__init__(vllm_config=vllm_config, device=device, runner=runner)
        self._runner = runner

        # Full CUDA graph capture state for the DSpark query forward +
        # sequential Markov greedy sampling loop.
        self._dspark_graphs: dict[int, tuple[torch.cuda.CUDAGraph, dict]] = {}
        self._cg_sizes: list[int] = []
        self._cg_seq_lens: torch.Tensor | None = None
        self._cg_block_table: torch.Tensor | None = None
        self._cg_next_token_ids: torch.Tensor | None = None
        self._cg_draft_token_ids: torch.Tensor | None = None
        self._cg_query_start_loc: torch.Tensor | None = None

    @override
    def _create_draft_vllm_config(self) -> VllmConfig:
        base = super()._create_draft_vllm_config()
        # Dense sliding-window MLA draft layers do not use the target's sparse
        # fp8_ds_mla KV cache layout.
        if "MistralLarge4DSparkModel" in (
            self.draft_model_config.architectures or []
        ):
            base = replace(
                base,
                cache_config=replace(base.cache_config, cache_dtype="auto"),
            )
        return base

    @override
    def _maybe_share_embeddings(self, target_language_model: nn.Module) -> None:
        inner_model = getattr(target_language_model, "model", None)
        if inner_model is None:
            raise AttributeError("Target model does not have 'model' attribute")
        target_embed_tokens = getattr(inner_model, "embed_tokens", None)
        if target_embed_tokens is not None and not isinstance(
            target_embed_tokens, PPMissingLayer
        ):
            logger.info(
                "Sharing target model embed_tokens with DSpark draft model "
                "(pp_world_size=%d).",
                get_pp_group().world_size,
            )
            self.model.model.embed_tokens = target_embed_tokens
            return
        raise RuntimeError(
            "DSpark draft model requires target_language_model.model.embed_tokens "
            "to be loaded on the last PP rank."
        )

    @override
    def initialize_cudagraph_keys(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Target cudagraph buckets are in target-token units (multiples of 4);
        # DSpark manages its own request-level FULL CUDA graphs in
        # capture_dspark_cudagraphs() (multiples of num_query_per_req=3).
        self.cudagraph_dispatcher.initialize_cudagraph_keys(CUDAGraphMode.NONE)

    @override
    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
    ) -> tuple[CUDAGraphMode, int, torch.Tensor | None]:
        # Mistral Large 4 DSpark is a dense MLA draft (no MoE/EP), so it needs
        # no cross-DP batch coordination or padding.
        return CUDAGraphMode.NONE, num_tokens, None

    @torch.inference_mode()
    def capture_dspark_cudagraphs(self, graph_pool=None) -> int:
        """Capture FULL CUDA graphs covering the 3-layer DSpark backbone,
        lm_head projection, and sequential RNN Markov greedy sampling."""
        if (
            os.environ.get("VLLM_DSPARK_CUDAGRAPH", "1") != "1"
            or not self.sample_from_anchor
            or self.num_speculative_tokens <= 0
            or self._runner is None
            or self.kv_cache_gid < 0
        ):
            return 0

        max_capture_reqs = min(self.max_batch_size, max(_DEFAULT_DSPARK_CG_REQ_SIZES))
        sizes = [s for s in _DEFAULT_DSPARK_CG_REQ_SIZES if s <= max_capture_reqs]
        if max_capture_reqs not in sizes and max_capture_reqs > 0:
            sizes.append(max_capture_reqs)
        sizes.sort()
        if not sizes:
            return 0

        bt_dev = self._runner.input_batch.block_table[
            self.kv_cache_gid
        ].get_device_tensor(1)
        max_blocks = bt_dev.shape[1]
        max_cg_reqs = sizes[-1]
        n_query = self.num_query_per_req
        n_spec = self.num_speculative_tokens
        has_recurrent = getattr(self.model, "has_recurrent_markov_head", False)

        self._cg_sizes = sizes
        self._cg_seq_lens = torch.ones(
            max_cg_reqs, dtype=torch.int32, device=self.device
        )
        self._cg_block_table = torch.zeros(
            (max_cg_reqs, max_blocks), dtype=torch.int32, device=self.device
        )
        self._cg_next_token_ids = torch.zeros(
            max_cg_reqs, dtype=torch.int64, device=self.device
        )
        self._cg_draft_token_ids = torch.empty(
            (max_cg_reqs, n_spec), dtype=torch.int64, device=self.device
        )
        self._cg_query_start_loc = (
            torch.arange(max_cg_reqs + 1, dtype=torch.int32, device=self.device)
            * n_query
        )

        # Sliding-window attention uses a constant window-bounded split count,
        # so capturing with max_seq_len equal to the window covers all seq_lens.
        draft_sw = getattr(self.draft_model_config.hf_config, "sliding_window", None)
        max_seq_len_cg = (
            min(
                self.vllm_config.model_config.max_model_len,
                int(draft_sw) + n_spec,
            )
            if draft_sw is not None
            else self.vllm_config.model_config.max_model_len
        )

        captured = 0
        # Capture largest batch size first so the graph memory pool grows once.
        for bs in reversed(sizes):
            n_tok = bs * n_query
            qsl_cpu = torch.arange(bs + 1, dtype=torch.int32) * n_query
            cg_cad = CommonAttentionMetadata(
                query_start_loc=self._cg_query_start_loc[: bs + 1],
                seq_lens=self._cg_seq_lens[:bs],
                query_start_loc_cpu=qsl_cpu,
                _seq_lens_cpu=None,
                _num_computed_tokens_cpu=None,
                seq_lens_cpu_upper_bound=torch.full(
                    (bs,), max_seq_len_cg, dtype=torch.int32
                ),
                num_reqs=bs,
                num_actual_tokens=n_tok,
                max_query_len=n_query,
                max_seq_len=max_seq_len_cg,
                block_table_tensor=self._cg_block_table[:bs],
                slot_mapping=self._slot_mapping_buffer[:n_tok],
                causal=self.dflash_causal,
            )
            _, per_layer_attn_metadata = self.build_per_group_and_layer_attn_metadata(
                cg_cad
            )
            slot_mapping_dict = self._get_slot_mapping(
                n_tok, self._slot_mapping_buffer[:n_tok]
            )

            self.input_ids[:n_tok].zero_()
            self.positions[:n_tok].zero_()
            self._slot_mapping_buffer[:n_tok].fill_(PADDING_SLOT_ID)
            self._cg_seq_lens[:bs].fill_(1)
            self._cg_block_table[:bs].zero_()
            self._cg_next_token_ids[:bs].zero_()

            def _graph_body(
                _bs=bs,
                _n_tok=n_tok,
                _meta=per_layer_attn_metadata,
                _sm=slot_mapping_dict,
            ) -> None:
                with set_forward_context(
                    _meta,
                    self.vllm_config,
                    num_tokens=_n_tok,
                    num_tokens_across_dp=None,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    slot_mapping=_sm,
                ):
                    last_hidden = self.model(
                        input_ids=self.input_ids[:_n_tok],
                        positions=self.positions[:_n_tok],
                        inputs_embeds=None,
                    )
                base_logits = self.model.compute_logits(last_hidden).view(
                    _bs, n_spec, -1
                )
                hidden_by_step = last_hidden.view(_bs, n_spec, -1)
                prev = self._cg_next_token_ids[:_bs]
                state: torch.Tensor | None = None
                for i in range(n_spec):
                    if has_recurrent:
                        markov_embed, state = self.model.markov_step(
                            prev, hidden_by_step[:, i], state
                        )
                    else:
                        markov_embed = self.model.markov_embed(prev)
                    bias = self.model.markov_bias(markov_embed)
                    sampled_i = (base_logits[:, i] + bias).argmax(dim=-1)
                    self._cg_draft_token_ids[:_bs, i].copy_(sampled_i)
                    prev = sampled_i

            # Warmup once before capture to trigger Triton JIT and cuBLAS setup.
            _graph_body()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, pool=graph_pool, stream=torch.cuda.current_stream()
            ):
                _graph_body()
            self._dspark_graphs[bs] = (graph, per_layer_attn_metadata)
            captured += 1

        torch.cuda.synchronize()
        logger.info(
            "Captured %d FULL CUDA graphs for DSpark proposer (req sizes=%s).",
            captured,
            sizes,
        )
        return captured

    @override
    @torch.inference_mode()
    def dummy_run(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
        is_graph_capturing: bool = False,
        slot_mappings: dict[str, torch.Tensor] | None = None,
    ) -> None:
        # Position-specific DSpark masks require whole blocks of
        # num_query_per_req tokens.
        num_query_tokens = min(num_tokens, self.max_query_tokens)
        num_query_tokens = max(
            self.num_query_per_req,
            (num_query_tokens // self.num_query_per_req) * self.num_query_per_req,
        )
        cudagraph_runtime_mode, num_input_tokens, num_tokens_across_dp = (
            self._determine_batch_execution_and_padding(
                num_query_tokens, use_cudagraphs=False
            )
        )

        if (
            self._draft_attn_layer_names
            and slot_mappings is not None
            and next(iter(self._draft_attn_layer_names)) in slot_mappings
        ):
            slot_mapping_dict = self._get_slot_mapping(num_input_tokens)
        else:
            slot_mapping_dict = slot_mappings or {}

        context_positions = self._context_positions_buffer[:num_tokens]
        context_states = self.hidden_states[:num_tokens]
        self.model.precompute_and_store_context_kv(context_states, context_positions)
        with set_forward_context(
            None,
            self.vllm_config,
            num_tokens=num_input_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=slot_mapping_dict,
        ):
            self.model(
                input_ids=self.input_ids[:num_input_tokens],
                positions=self._get_positions(num_input_tokens),
                inputs_embeds=None,
            )

    @override
    def propose(
        self,
        num_speculative_tokens,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        common_attn_metadata: CommonAttentionMetadata,
        sampling_metadata: SamplingMetadata,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        num_rejected_tokens_gpu: torch.Tensor | None = None,
        slot_mappings: dict[str, torch.Tensor]
        | list[dict[str, torch.Tensor]]
        | None = None,
    ) -> torch.Tensor:
        self.num_speculative_tokens = num_speculative_tokens
        self._last_draft_probs = None
        batch_size = common_attn_metadata.batch_size()

        target_hidden_states = self.model.combine_hidden_states(target_hidden_states)
        assert target_hidden_states.shape[-1] == self.hidden_size

        num_tokens, token_indices_to_sample, common_attn_metadata = (
            self.set_inputs_first_pass(
                target_token_ids=target_token_ids,
                next_token_ids=next_token_ids,
                target_positions=target_positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                cad=common_attn_metadata,
                num_rejected_tokens_gpu=num_rejected_tokens_gpu,
            )
        )

        collect_probs = (
            self._enable_probabilistic_draft_probs
            and not sampling_metadata.all_greedy
        )

        # Fast path: replay FULL CUDA graph covering backbone + lm_head + RNN Markov.
        if (
            self._dspark_graphs
            and not collect_probs
            and self.sample_from_anchor
            and self.num_speculative_tokens == self.num_query_per_req
            and batch_size <= self._cg_sizes[-1]
        ):
            assert self._cg_seq_lens is not None
            assert self._cg_block_table is not None
            assert self._cg_next_token_ids is not None
            assert self._cg_draft_token_ids is not None

            # Pre-insert target context KVs into the draft KV cache.
            num_context = self._dflash_num_context
            self.model.precompute_and_store_context_kv(
                self._dflash_hidden_states,
                self._context_positions_buffer[:num_context],
                self._context_slot_mapping_buffer[:num_context],
            )

            bs_pad = self._cg_sizes[bisect_left(self._cg_sizes, batch_size)]
            n_tok_pad = bs_pad * self.num_query_per_req
            vocab_size = self.model.config.vocab_size

            self._cg_seq_lens[:batch_size].copy_(common_attn_metadata.seq_lens)
            bt = common_attn_metadata.block_table_tensor
            self._cg_block_table[:batch_size, : bt.shape[1]].copy_(bt)
            self._cg_next_token_ids[:batch_size].copy_(
                next_token_ids.to(torch.int64).clamp(0, vocab_size - 1)
            )
            if bs_pad > batch_size:
                self._cg_seq_lens[batch_size:bs_pad].fill_(1)
                self._cg_block_table[batch_size:bs_pad, 0].zero_()
                self._slot_mapping_buffer[num_tokens:n_tok_pad].fill_(PADDING_SLOT_ID)
                self.input_ids[num_tokens:n_tok_pad].zero_()
                self.positions[num_tokens:n_tok_pad].zero_()
                self._cg_next_token_ids[batch_size:bs_pad].zero_()

            self._dspark_graphs[bs_pad][0].replay()
            return self._cg_draft_token_ids[:batch_size].clone()

        _, per_layer_attn_metadata = self.build_per_group_and_layer_attn_metadata(
            common_attn_metadata
        )

        cudagraph_runtime_mode, num_input_tokens, num_tokens_across_dp = (
            self._determine_batch_execution_and_padding(
                num_tokens, use_cudagraphs=False
            )
        )

        model_kwargs, slot_mapping_size = self.build_model_inputs_first_pass(
            num_tokens, num_input_tokens, mm_embed_inputs
        )

        with set_forward_context(
            per_layer_attn_metadata,
            self.vllm_config,
            num_tokens=num_input_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=self._get_slot_mapping(
                slot_mapping_size, common_attn_metadata.slot_mapping
            ),
        ):
            last_hidden_states = self.model(**model_kwargs)

        sample_hidden_states = last_hidden_states[token_indices_to_sample]
        if self.num_speculative_tokens == 0:
            return torch.empty(
                batch_size,
                0,
                device=sample_hidden_states.device,
                dtype=torch.int64,
            )

        n_spec = self.num_speculative_tokens
        # Base logits (soft-capped by the model's logits_processor).
        base_logits = self.model.compute_logits(sample_hidden_states).view(
            batch_size, n_spec, -1
        )
        hidden_by_step = sample_hidden_states.view(batch_size, n_spec, -1)
        vocab_size = base_logits.shape[-1]

        draft_token_ids = torch.empty(
            (batch_size, n_spec),
            dtype=torch.int64,
            device=sample_hidden_states.device,
        )
        draft_probs_list: list[torch.Tensor] | None = [] if collect_probs else None

        has_recurrent = getattr(self.model, "has_recurrent_markov_head", False)
        prev = next_token_ids.to(torch.int64).clamp(0, vocab_size - 1)
        state: torch.Tensor | None = None

        for i in range(n_spec):
            if has_recurrent:
                markov_embed, state = self.model.markov_step(
                    prev, hidden_by_step[:, i], state
                )
            else:
                markov_embed = self.model.markov_embed(prev)
            # Markov transition bias is NOT soft-capped.
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i] + bias
            sampled_i, probs_i = self._sample_from_logits(logits_i, sampling_metadata)
            draft_token_ids[:, i] = sampled_i
            if draft_probs_list is not None and probs_i is not None:
                draft_probs_list.append(probs_i)
            prev = sampled_i

        if draft_probs_list:
            self._last_draft_probs = torch.stack(draft_probs_list, dim=1).contiguous()
        return draft_token_ids
