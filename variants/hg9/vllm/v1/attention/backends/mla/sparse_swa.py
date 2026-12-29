# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

import vllm.envs as envs
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    refresh_step_object,
    replace_metadata,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.flashmla import FlashMLASchedMeta, get_mla_metadata
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.unified_kv.config import get_unified_kv_config

if TYPE_CHECKING:
    from vllm.v1.worker.block_table import BlockTable

# DeepseekV4 decode layer types, keyed by compress_ratio. Each type has a distinct
# (topk, extra_topk, extra_page_block_size) config, so they cannot share a
# FlashMLA tile-scheduler plan. Within a type, all ~60 DeepseekV4 layers share one
# plan per step because b / s_q / h_q / page_block_sizes / topks are identical.
_LAYER_TYPE_SWAONLY = "swaonly"
_LAYER_TYPE_C4A = "c4a"
_LAYER_TYPE_C128A = "c128a"
# Unified KV split attention runs a second C4A pass over the staging arena. Its
# extra_topk width and extra page block size differ from the local pass, and
# FlashMLASchedMeta asserts those fields match the plan it was initialized
# with, so the remote pass needs its own plan holder.
_LAYER_TYPE_C4A_REMOTE = "c4a_remote"


def _layer_type_for(compress_ratio: int) -> str:
    if compress_ratio <= 1:
        return _LAYER_TYPE_SWAONLY
    if compress_ratio == 4:
        return _LAYER_TYPE_C4A
    if compress_ratio == 128:
        return _LAYER_TYPE_C128A
    raise ValueError(
        f"Unsupported DeepseekV4 compress_ratio={compress_ratio}; "
        "expected 1, 4, or 128."
    )


class DeepseekV4SWACache(torch.nn.Module, AttentionLayerBase):
    def __init__(
        self,
        head_dim: int,
        window_size: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config: CacheConfig,
    ):
        super().__init__()
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        self.window_size = window_size
        self.prefix = prefix
        self.cache_config = cache_config
        self.dtype = dtype
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Block size is fixed at 64 by the SWA kernel requirement
        # (get_supported_kernel_block_sizes() == [MultipleOf(64)]). With the
        # default 64-token CSA storage page the SWA page (64 * 584B) also
        # matches the C4A main page, so both share packed tensor slots; smaller
        # CSA storage pages let the SWA page form its own packed bucket.
        self.block_size = 64
        # uint8: fp8_ds_mla UE8M0 paged layout. bfloat16 / float8_e4m3fn:
        # contiguous full-cache layout.
        assert self.dtype in (torch.uint8, torch.bfloat16, torch.float8_e4m3fn)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # fp8_ds_mla's UE8M0 paged layout needs 576B alignment; contiguous
        # bf16/fp8 cache uses the natural element-size page.
        uses_fp8_ds_mla_layout = self.cache_config.cache_dtype == "fp8_ds_mla"
        if envs.VLLM_DSV4_SWA_HALO and not (
            uses_fp8_ds_mla_layout and current_platform.is_cuda()
        ):
            raise ValueError(
                "VLLM_DSV4_SWA_HALO requires CUDA and the fp8_ds_mla KV cache."
            )
        return SlidingWindowMLASpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            sliding_window=self.window_size,
            cache_dtype_str=self.cache_config.cache_dtype,
            alignment=576 if uses_fp8_ds_mla_layout else None,
            model_version="deepseek_v4",
            carry_window_only=envs.VLLM_DSV4_SWA_HALO,
        )

    def forward(self): ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekSparseSWABackend


class DeepseekSparseSWABackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_SPARSE_SWA"

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(64)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 256

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @staticmethod
    def get_builder_cls() -> type["DeepseekSparseSWAMetadataBuilder"]:
        if current_platform.is_rocm():
            from vllm.models.deepseek_v4.amd.rocm import (
                DeepseekV4ROCMAiterSparseSWAMetadataBuilder,
            )

            return DeepseekV4ROCMAiterSparseSWAMetadataBuilder
        return DeepseekSparseSWAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        assert num_kv_heads == 1
        if cache_dtype_str == "fp8_ds_mla":
            # DeepseekV4 SWA: 584B per token (448 NoPE + 128 RoPE + 8 fp8 scale).
            # head_size passed in is the semantic head_dim (512).
            return (num_blocks, block_size, 584)
        else:
            return (num_blocks, block_size, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3)
        return (0, 1, 2)


@dataclass
class DeepseekSparseSWAMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int
    # VLLM_DSV4_SWA_HALO: slot_mapping with -1 for tokens on null blocks; the
    # insert keeps only these rows in the paged cache. None without the halo.
    insert_slot_mapping: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None  # [num_seqs]
    query_start_loc: torch.Tensor | None = None  # [num_seqs + 1]
    query_start_loc_cpu: torch.Tensor | None = None  # [num_seqs + 1]

    is_valid_token: torch.Tensor | None = None  # [num_tokens]
    token_to_req_indices: torch.Tensor | None = None  # [num_tokens]
    # Request ids in batch order ([num_reqs]), used by Unified KV split
    # attention to map token->req indices to the string ids the staging arena
    # keys on. None when Unified KV is disabled.
    unified_kv_request_ids: tuple[str | None, ...] | None = None
    unified_kv_request_generations: tuple[int, ...] | None = None
    unified_kv_prompt_lens: tuple[int, ...] | None = None
    # Host-side copy of seq_lens for the Unified KV admission clock. The
    # builder already holds these values on the host; carrying them here
    # avoids a per-layer seq_lens.tolist() D2H sync on the decode hot path.
    unified_kv_seq_lens_cpu: tuple[int, ...] | None = None
    # CPU-side token identity is built once per scheduler step and reused by
    # every C4A layer.  Recomputing req_ids.detach().cpu().tolist() in each
    # layer otherwise repeats the same synchronization and Python mapping work.
    unified_kv_token_request_ids: tuple[str | None, ...] | None = None
    unified_kv_token_request_generations: tuple[int, ...] | None = None
    decode_swa_indices: torch.Tensor | None = None  # [num_decode_tokens, window_size]
    decode_swa_lens: torch.Tensor | None = None  # [num_decode_tokens]
    # Paged-coordinate prefill SWA indices/lens (FP8 paged-direct prefill).
    prefill_swa_indices: torch.Tensor | None = (
        None  # [num_prefill_tokens, 1, window_size]
    )
    prefill_swa_lens: torch.Tensor | None = None  # [num_prefill_tokens]

    # Number of decode/prefill requests/tokens (batch is reordered: decodes first)
    num_decodes: int = 0
    num_prefills: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0

    # Pre-computed prefill metadata shared across all DeepseekV4 attention layers.
    prefill_seq_lens: torch.Tensor | None = None
    prefill_seq_lens_cpu: torch.Tensor | None = None
    prefill_gather_lens: torch.Tensor | None = None
    prefill_query_lens_cpu: torch.Tensor | None = None
    prefill_window_size: int = 0
    prefill_max_model_len: int = 0
    prefill_max_num_batched_tokens: int = 0

    # Per-layer-type FlashMLA tile-scheduler metadata. One FlashMLASchedMeta
    # per present DeepseekV4 layer type, shared across all ~60 layers of that type
    # within a decode step. The first forward call of a given type triggers
    # the in-kernel planner (which also allocates tile_scheduler_metadata and
    # num_splits via PyTorch's graph-aware allocator); subsequent same-type
    # calls skip planning and reuse the plan. Fresh instance per build(), so
    # have_initialized is always False at the start of a step and the plan
    # is re-derived from current seq_lens / topk_length on replay.
    # None for layer types the model does not use (or when num_decode_tokens
    # is zero).
    tile_sched_swaonly: "FlashMLASchedMeta | None" = None
    tile_sched_c4a: "FlashMLASchedMeta | None" = None
    tile_sched_c128a: "FlashMLASchedMeta | None" = None
    # Separate plan for the Unified KV split-attention remote pass (see
    # _LAYER_TYPE_C4A_REMOTE). None unless split attention is active.
    tile_sched_c4a_remote: "FlashMLASchedMeta | None" = None
    flashinfer_sparse_index_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )

    def get_prefill_chunk_plan(
        self, compress_ratio: int, prefill_chunk_size: int
    ) -> list[tuple[int, int, int, int]]:
        if self.num_prefills == 0:
            return []

        assert self.prefill_seq_lens_cpu is not None
        assert self.prefill_query_lens_cpu is not None

        # query_len <= max_num_batched_tokens and
        # gather_len = query_len + min(prefix_len, window_size - 1), so the
        # worst-case gathered width is bounded by
        # max_num_batched_tokens + window_size - 1. The compressed prefix pool
        # is bounded by ceil(max_model_len / compress_ratio).
        max_workspace_area = prefill_chunk_size * (
            (
                0
                if compress_ratio <= 1
                else cdiv(self.prefill_max_model_len, compress_ratio)
            )
            + self.prefill_window_size
            + self.prefill_max_num_batched_tokens
        )
        prefix_lens_cpu = self.prefill_seq_lens_cpu - self.prefill_query_lens_cpu
        gather_lens_cpu = self.prefill_query_lens_cpu + torch.clamp(
            prefix_lens_cpu, min=0, max=self.prefill_window_size - 1
        )
        compressed_lens_cpu = (
            torch.zeros_like(self.prefill_seq_lens_cpu)
            if compress_ratio <= 1
            else torch.div(
                self.prefill_seq_lens_cpu,
                compress_ratio,
                rounding_mode="floor",
            )
        )

        chunk_plan: list[tuple[int, int, int, int]] = []
        chunk_start = 0
        while chunk_start < self.num_prefills:
            chunk_max_compressed = int(compressed_lens_cpu[chunk_start].item())
            chunk_max_gather = int(gather_lens_cpu[chunk_start].item())
            chunk_end = chunk_start + 1

            while chunk_end < self.num_prefills:
                candidate_max_compressed = max(
                    chunk_max_compressed,
                    int(compressed_lens_cpu[chunk_end].item()),
                )
                candidate_max_gather = max(
                    chunk_max_gather,
                    int(gather_lens_cpu[chunk_end].item()),
                )
                candidate_width = candidate_max_compressed + candidate_max_gather
                candidate_area = (chunk_end - chunk_start + 1) * candidate_width
                if candidate_area > max_workspace_area:
                    break
                chunk_max_compressed = candidate_max_compressed
                chunk_max_gather = candidate_max_gather
                chunk_end += 1

            chunk_plan.append(
                (
                    chunk_start,
                    chunk_end,
                    chunk_max_compressed,
                    chunk_max_compressed + chunk_max_gather,
                )
            )
            chunk_start = chunk_end

        return chunk_plan


class DeepseekSparseSWADecodeGroup:
    """Build uniform-length decode windows into each member's existing buffers."""

    def __init__(
        self,
        members: list[tuple["DeepseekSparseSWAMetadataBuilder", "BlockTable"]],
    ) -> None:
        # Builders own this group; do not retain their GPU buffers in a cycle.
        self.members = [(weakref.proxy(member), table) for member, table in members]
        builder = members[0][0]
        self.window_size = builder.window_size
        self.block_size = builder.block_size
        self.max_tokens = builder.decode_swa_lens.numel()
        self.max_reqs = min(table.block_table.gpu.shape[0] for _, table in members)
        # Six pointers followed by block-table and output row strides.
        with torch.inference_mode(False):
            self.descriptors = torch.empty(
                (len(members), 8), dtype=torch.uint64, device=builder.device
            )
        self.query_start_loc_cpu: torch.Tensor | None = None
        self.num_decode_tokens = 0
        self.num_actual_tokens = 0
        self._ready = False
        self.refresh()
        for member, _ in members:
            member._decode_group = self

    def refresh(self) -> None:
        """Refresh pointer values after wake without replacing the descriptor."""
        rows = [
            [
                table.slot_mapping.gpu.data_ptr(),
                table.block_table.gpu.data_ptr(),
                builder.is_valid_token.data_ptr(),
                builder.token_to_req_indices.data_ptr(),
                builder.decode_swa_indices.data_ptr(),
                builder.decode_swa_lens.data_ptr(),
                table.block_table.gpu.stride(0),
                builder.decode_swa_indices.stride(0),
            ]
            for builder, table in self.members
        ]
        self.descriptors.copy_(torch.tensor(rows, dtype=torch.uint64))
        self.query_start_loc_cpu = None
        self._ready = False

    def ensure(
        self,
        query_start_loc_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        num_decode_tokens: int,
    ) -> bool:
        if (
            self.query_start_loc_cpu is query_start_loc_cpu
            and self.num_decode_tokens == num_decode_tokens
        ):
            return self._ready

        # Retain the object, not its id: the runner creates a fresh CPU view
        # each step, while all group copies in that step share this object.
        self.query_start_loc_cpu = query_start_loc_cpu
        self.num_decode_tokens = num_decode_tokens
        self.num_actual_tokens = int(query_start_loc_cpu[-1].item())
        self._ready = False
        starts = query_start_loc_cpu.tolist()
        # Speculative decoding gives every request 1 + k query tokens.
        query_len = max(starts[1] if len(starts) > 1 else 1, 1)
        num_reqs = self.num_actual_tokens // query_len
        if not (
            0 < num_decode_tokens <= self.max_tokens
            and 0 <= self.num_actual_tokens <= num_decode_tokens
            and num_reqs * query_len == self.num_actual_tokens
            and num_reqs <= self.max_reqs
            and num_reqs <= seq_lens.numel()
        ):
            return False

        # A uniform max_query_len alone does not rule out a shorter or empty
        # request in the middle. Only a constant-stride prefix with empty
        # trailing requests has req_idx == token_idx // query_len. Check on
        # the host once for the entire group.
        if any(
            value != min(index * query_len, self.num_actual_tokens)
            for index, value in enumerate(starts)
        ):
            return False

        _compute_grouped_swa_decode_kernel[(num_decode_tokens + 1, len(self.members))](
            self.descriptors,
            seq_lens,
            num_decode_tokens,
            self.num_actual_tokens,
            query_len,
            WINDOW_SIZE=self.window_size,
            BLOCK_SIZE=self.block_size,
            MAX_TOKENS=self.max_tokens,
            TRITON_BLOCK_SIZE=1024,
        )
        self._ready = True
        return True


def _new_tile_sched() -> FlashMLASchedMeta:
    return get_mla_metadata()[0]


class DeepseekSparseSWAMetadataBuilder(AttentionMetadataBuilder):
    """Builds metadata for DeepseekV4 SWA cache.

    Similar to the indexer, this handles mixed batches by:
    1. Using split_decodes_and_prefills() to determine the boundary
    2. Building separate metadata for decode and prefill portions

    Supports:
    - Mixed decode/prefill batches
    - MTP (Multi-Token Prediction) where decode has query_len > 1
    - Chunked prefill (aligns with the indexer's chunking)
    """

    # Base threshold: query_len <= 1 is decode
    reorder_batch_threshold: int = 1
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Packed SWA groups of the same spec differ only in block table and slot
    # mapping; everything else in the metadata is shared per step.
    supports_update_block_table = True
    insert_slot_mapping: torch.Tensor | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.kv_cache_spec, SlidingWindowMLASpec | MLAAttentionSpec)
        mla_spec = cast(SlidingWindowMLASpec | MLAAttentionSpec, self.kv_cache_spec)
        self.head_size = mla_spec.head_size  # Already considered quantization.
        self.compress_ratio = mla_spec.compress_ratio
        self.block_size = mla_spec.block_size
        self.max_model_len = self.vllm_config.model_config.max_model_len
        self.max_num_batched_tokens = (
            self.vllm_config.scheduler_config.max_num_batched_tokens
        )

        # Handle MTP: adjust decode_threshold like the indexer does
        self.num_speculative_tokens = (
            self.vllm_config.speculative_config.num_speculative_tokens
            if self.vllm_config.speculative_config
            else 0
        )
        # With MTP, decode can have query_len up to 1 + num_speculative_tokens.
        # Must match the threshold used by the indexer and flashmla_sparse so
        # that all backends agree on the decode/prefill split.
        self.decode_threshold = (
            self.reorder_batch_threshold + self.num_speculative_tokens
        )

        hf_config = self.vllm_config.model_config.hf_config
        assert hasattr(hf_config, "sliding_window")
        self.window_size = hf_config.sliding_window

        # Detect which DeepseekV4 layer types this model uses so we only build a
        # FlashMLA tile-scheduler plan for types that will actually be called.
        # Models without compress_ratios (pure SWA) fall back to swaonly.
        compress_ratios = getattr(hf_config, "compress_ratios", None) or [1]
        self._layer_types: set[str] = set()
        for ratio in compress_ratios:
            self._layer_types.add(_layer_type_for(int(ratio)))

        # Unified KV split attention adds a second C4A pass over the staging
        # arena. Allocate its plan holder only when the feature can actually
        # run, so the default path keeps exactly the plans it had before.
        self._needs_c4a_remote_plan = (
            _LAYER_TYPE_C4A in self._layer_types
            and get_unified_kv_config().split_attention_enabled
        )
        if self._needs_c4a_remote_plan:
            self._layer_types.add(_LAYER_TYPE_C4A_REMOTE)

        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        self.token_to_req_indices = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_indices = torch.zeros(
            max_tokens,
            1,
            self.window_size,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_lens = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        # Allocated unconditionally — consumer picks paged-direct vs dequant
        # at call time.
        self.prefill_swa_indices = torch.zeros(
            max_tokens,
            1,
            self.window_size,
            dtype=torch.int32,
            device=self.device,
        )
        self.prefill_swa_lens = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        self.is_valid_token = torch.zeros(
            max_tokens,
            dtype=torch.bool,
            device=self.device,
        )
        self.insert_slot_mapping = (
            torch.empty(max_tokens, dtype=torch.int64, device=self.device)
            if isinstance(mla_spec, SlidingWindowMLASpec) and mla_spec.carry_window_only
            else None
        )
        self._decode_group: DeepseekSparseSWADecodeGroup | None = None

    def _build_insert_slot_mapping(
        self, slot_mapping: torch.Tensor
    ) -> torch.Tensor | None:
        """Slots of the tokens on materialized blocks, -1 on null blocks."""
        if self.insert_slot_mapping is None:
            return None
        insert_slot_mapping = self.insert_slot_mapping[: slot_mapping.shape[0]]
        insert_slot_mapping.copy_(slot_mapping)
        # The null block is block 0.
        insert_slot_mapping.masked_fill_(slot_mapping < self.block_size, -1)
        return insert_slot_mapping

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekSparseSWAMetadata:
        """Build SWA metadata for mixed decode/prefill batches.

        The batch is assumed to be reordered with decodes first (by vLLM scheduler).
        We use split_decodes_and_prefills() to find the boundary, then build
        separate window_topk_idxs for each portion.

        For prefill, we use chunked prefill to align with the indexer's chunking.
        """
        num_reqs = common_attn_metadata.num_reqs
        seq_lens = common_attn_metadata.seq_lens
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        # Split into decode and prefill portions using configurable threshold
        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                common_attn_metadata, decode_threshold=self.decode_threshold
            )
        )

        group = self._decode_group
        grouped_decode = (
            group is not None
            and num_prefills == 0
            and group.ensure(query_start_loc_cpu, seq_lens, num_decode_tokens)
        )
        # NOTE: Ensure all metadata tensors maintain fixed memory addresses
        # for CUDA graph compatibility.
        query_lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        is_valid_token = self.is_valid_token[: slot_mapping.shape[0]]
        if grouped_decode:
            assert group is not None
            token_to_req_indices = self.token_to_req_indices[: group.num_actual_tokens]
        else:
            x = torch.repeat_interleave(torch.arange(num_reqs), query_lens).pin_memory()
            token_to_req_indices = self.token_to_req_indices[: x.shape[0]]
            token_to_req_indices.copy_(x, non_blocking=True)
            is_valid_token.copy_(slot_mapping >= 0)

            if num_decode_tokens > 0:
                self.decode_swa_lens[num_decode_tokens:] = 0
                _compute_swa_indices_and_lens_kernel[(num_decode_tokens,)](
                    self.decode_swa_indices,
                    self.decode_swa_indices.stride(0),
                    self.decode_swa_lens,
                    self.window_size,
                    query_start_loc,
                    seq_lens,
                    token_to_req_indices,
                    is_valid_token,
                    block_table,
                    block_table.stride(0),
                    self.block_size,
                    token_offset=0,
                    TRITON_BLOCK_SIZE=1024,
                )

        # Prefill SWA indices live in paged coordinates. `token_offset` lets
        # the kernel read is_valid_token / token_to_req_indices at absolute
        # prefill positions while writing output starting at index 0.
        if num_prefill_tokens > 0:
            prefill_swa_indices = self.prefill_swa_indices[:num_prefill_tokens]
            prefill_swa_lens = self.prefill_swa_lens[:num_prefill_tokens]
            _compute_swa_indices_and_lens_kernel[(num_prefill_tokens,)](
                prefill_swa_indices,
                prefill_swa_indices.stride(0),
                prefill_swa_lens,
                self.window_size,
                query_start_loc,
                seq_lens,
                token_to_req_indices,
                is_valid_token,
                block_table,
                block_table.stride(0),
                self.block_size,
                token_offset=num_decode_tokens,
                TRITON_BLOCK_SIZE=1024,
            )

        # Pre-compute DeepseekV4 prefill metadata shared across all attention layers.
        deepseek_v4_fields = self._build_deepseek_v4_metadata(
            num_decodes,
            num_prefills,
            seq_lens,
            seq_lens_cpu,
            query_start_loc,
            query_start_loc_cpu,
        )
        unified_kv_token_request_ids = None
        unified_kv_token_request_generations = None
        unified_kv_seq_lens_cpu = None
        if (
            common_attn_metadata.unified_kv_request_ids is not None
            and len(common_attn_metadata.unified_kv_request_ids) == num_reqs
        ):
            request_ids = common_attn_metadata.unified_kv_request_ids
            request_generations = common_attn_metadata.unified_kv_request_generations
            if request_generations is None or len(request_generations) != num_reqs:
                request_generations = (0,) * len(request_ids)
            query_lens_cpu = query_lens.tolist()
            token_request_ids_list: list[str | None] = []
            token_request_generations_list: list[int] = []
            for request_idx, query_len in enumerate(query_lens_cpu):
                token_request_ids_list.extend([request_ids[request_idx]] * query_len)
                token_request_generations_list.extend(
                    [request_generations[request_idx]] * query_len
                )
            unified_kv_token_request_ids = tuple(token_request_ids_list)
            unified_kv_token_request_generations = tuple(token_request_generations_list)
            unified_kv_seq_lens_cpu = tuple(
                int(v) for v in common_attn_metadata.seq_lens_cpu[:num_reqs].tolist()
            )

        # Per-layer-type tile-scheduler plan holders. Empty FlashMLASchedMeta
        # per present DeepseekV4 layer type; the first flash_mla_with_kvcache call of
        # each type triggers the planner and all same-type layers reuse the
        # resulting plan for the rest of the step.
        tile_sched = self.build_tile_scheduler(num_decode_tokens)

        return DeepseekSparseSWAMetadata(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            block_table=block_table,
            slot_mapping=slot_mapping,
            insert_slot_mapping=self._build_insert_slot_mapping(slot_mapping),
            is_valid_token=is_valid_token,
            token_to_req_indices=token_to_req_indices,
            unified_kv_request_ids=common_attn_metadata.unified_kv_request_ids,
            unified_kv_request_generations=(
                common_attn_metadata.unified_kv_request_generations
            ),
            unified_kv_prompt_lens=common_attn_metadata.unified_kv_prompt_lens,
            unified_kv_seq_lens_cpu=unified_kv_seq_lens_cpu,
            unified_kv_token_request_ids=unified_kv_token_request_ids,
            unified_kv_token_request_generations=(unified_kv_token_request_generations),
            decode_swa_indices=self.decode_swa_indices[:num_decode_tokens],
            decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            prefill_swa_indices=(
                self.prefill_swa_indices[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            prefill_swa_lens=(
                self.prefill_swa_lens[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            block_size=self.block_size,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            tile_sched_swaonly=tile_sched[_LAYER_TYPE_SWAONLY],
            tile_sched_c4a=tile_sched[_LAYER_TYPE_C4A],
            tile_sched_c128a=tile_sched[_LAYER_TYPE_C128A],
            tile_sched_c4a_remote=tile_sched[_LAYER_TYPE_C4A_REMOTE],
            **deepseek_v4_fields,  # type: ignore[arg-type]
        )

    def update_block_table(
        self,
        metadata: DeepseekSparseSWAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> DeepseekSparseSWAMetadata:
        """Re-derive this group's buffers from another group's metadata.

        The cached metadata comes from a packed group of the same spec in the
        same step: batch-shaped fields (unified_kv tuples, tile-scheduler
        holders, decode/prefill split) are identical across groups and reused
        as-is, while everything derived from the block table or the slot
        mapping is recomputed into this builder's own fixed buffers. The SWA
        index kernel resolves window pages through each group's block table;
        a bound decode group computes all members together on the first call.
        """
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_prefill_tokens
        group = self._decode_group
        if (
            group is not None
            and metadata.num_prefills == 0
            and num_prefill_tokens == 0
            and metadata.query_start_loc_cpu is not None
            and metadata.seq_lens is not None
            and group.ensure(
                metadata.query_start_loc_cpu, metadata.seq_lens, num_decode_tokens
            )
        ):
            return replace_metadata(
                metadata,
                block_table=blk_table,
                slot_mapping=slot_mapping,
                insert_slot_mapping=self._build_insert_slot_mapping(slot_mapping),
                is_valid_token=self.is_valid_token[: slot_mapping.shape[0]],
                token_to_req_indices=(
                    self.token_to_req_indices[: group.num_actual_tokens]
                ),
                decode_swa_indices=self.decode_swa_indices[:num_decode_tokens],
                decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            )

        is_valid_token = self.is_valid_token[: slot_mapping.shape[0]]
        is_valid_token.copy_(slot_mapping >= 0)

        if num_decode_tokens > 0:
            self.decode_swa_lens[num_decode_tokens:] = 0
            _compute_swa_indices_and_lens_kernel[(num_decode_tokens,)](
                self.decode_swa_indices,
                self.decode_swa_indices.stride(0),
                self.decode_swa_lens,
                self.window_size,
                metadata.query_start_loc,
                metadata.seq_lens,
                metadata.token_to_req_indices,
                is_valid_token,
                blk_table,
                blk_table.stride(0),
                self.block_size,
                token_offset=0,
                TRITON_BLOCK_SIZE=1024,
            )

        prefill_swa_indices = None
        prefill_swa_lens = None
        if num_prefill_tokens > 0:
            prefill_swa_indices = self.prefill_swa_indices[:num_prefill_tokens]
            prefill_swa_lens = self.prefill_swa_lens[:num_prefill_tokens]
            _compute_swa_indices_and_lens_kernel[(num_prefill_tokens,)](
                prefill_swa_indices,
                prefill_swa_indices.stride(0),
                prefill_swa_lens,
                self.window_size,
                metadata.query_start_loc,
                metadata.seq_lens,
                metadata.token_to_req_indices,
                is_valid_token,
                blk_table,
                blk_table.stride(0),
                self.block_size,
                token_offset=num_decode_tokens,
                TRITON_BLOCK_SIZE=1024,
            )

        return replace(
            metadata,
            block_table=blk_table,
            slot_mapping=slot_mapping,
            insert_slot_mapping=self._build_insert_slot_mapping(slot_mapping),
            is_valid_token=is_valid_token,
            decode_swa_indices=self.decode_swa_indices[:num_decode_tokens],
            decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            prefill_swa_indices=prefill_swa_indices,
            prefill_swa_lens=prefill_swa_lens,
        )

    # The decode group recomputes every member's buffers whenever the query
    # layout object changes, which it does every step.
    steady_decode_refresh_multi_layout: ClassVar[bool] = True

    def supports_steady_decode_refresh(
        self, metadata: DeepseekSparseSWAMetadata
    ) -> bool:
        cls = type(self)
        group = self._decode_group
        return (
            cls.build is DeepseekSparseSWAMetadataBuilder.build
            and cls.update_block_table
            is DeepseekSparseSWAMetadataBuilder.update_block_table
            and group is not None
            and group._ready
            and group.query_start_loc_cpu is metadata.query_start_loc_cpu
        )

    def refresh_steady_decode(
        self,
        metadata: DeepseekSparseSWAMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        step_objects: dict[tuple[str, int], Any],
    ) -> DeepseekSparseSWAMetadata | None:
        """Relaunch the grouped decode window kernel and renew per-step fields."""
        cm = common_attn_metadata
        group = self._decode_group
        if (
            group is None
            or metadata.seq_lens is None
            or not group.ensure(
                cm.query_start_loc_cpu, metadata.seq_lens, metadata.num_decode_tokens
            )
        ):
            return None

        def seq_lens_cpu() -> tuple[int, ...]:
            return tuple(int(v) for v in cm.seq_lens_cpu[: cm.num_reqs].tolist())

        def renew(name: str, factory: Callable[[], Any]) -> Any:
            return refresh_step_object(
                step_objects, name, getattr(metadata, name), factory
            )

        return replace_metadata(
            metadata,
            query_start_loc_cpu=cm.query_start_loc_cpu,
            unified_kv_seq_lens_cpu=renew("unified_kv_seq_lens_cpu", seq_lens_cpu),
            tile_sched_swaonly=renew("tile_sched_swaonly", _new_tile_sched),
            tile_sched_c4a=renew("tile_sched_c4a", _new_tile_sched),
            tile_sched_c128a=renew("tile_sched_c128a", _new_tile_sched),
            tile_sched_c4a_remote=renew("tile_sched_c4a_remote", _new_tile_sched),
            flashinfer_sparse_index_cache=renew("flashinfer_sparse_index_cache", dict),
        )

    def build_tile_scheduler(
        self, num_decode_tokens: int
    ) -> dict[str, FlashMLASchedMeta | None]:
        """Allocate one empty ``FlashMLASchedMeta`` per present DeepseekV4 layer type.

        Returned instances have ``tile_scheduler_metadata`` / ``num_splits``
        set to ``None``; the FlashMLA C++ decode path will allocate them and
        run the tile-scheduler planner on the first ``flash_mla_with_kvcache``
        call of each type. Subsequent same-type calls reuse the plan because
        the tensors (and ``have_initialized``) are populated on the struct.

        Returns all-``None`` when there are no decode tokens this step, so
        ``_forward_decode`` sees a clean sentinel.
        """
        out: dict[str, FlashMLASchedMeta | None] = {
            _LAYER_TYPE_SWAONLY: None,
            _LAYER_TYPE_C4A: None,
            _LAYER_TYPE_C128A: None,
            _LAYER_TYPE_C4A_REMOTE: None,
        }
        if (
            num_decode_tokens == 0
            or current_platform.is_rocm()
            or current_platform.is_xpu()
            or current_platform.is_device_capability_family(120)
        ):
            return out
        for layer_type in self._layer_types:
            # get_mla_metadata() is the official FlashMLA entry point that
            # returns a fresh empty FlashMLASchedMeta; using it keeps this
            # call site aligned with the rest of the vLLM FlashMLA backends
            # that already go through the same stub.
            out[layer_type] = get_mla_metadata()[0]
        return out

    def _build_deepseek_v4_metadata(
        self,
        num_decodes: int,
        num_prefills: int,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
    ) -> dict[str, torch.Tensor | int | None]:
        """Pre-compute DeepseekV4 prefill metadata during the metadata build phase.

        Returns a dict of keyword arguments to pass to the
        DeepseekSparseSWAMetadata constructor.

        Note: C128A sparse metadata is computed by the FlashMLASparse builder
        (which owns the C128A block_table), not here.
        """
        result: dict[str, torch.Tensor | int | None] = {}

        # --- Prefill query metadata (single Triton kernel + CPU slicing) ---
        if num_prefills > 0:
            assert seq_lens_cpu is not None
            pfx_gather_lens = torch.empty(
                num_prefills, dtype=torch.int32, device=seq_lens.device
            )
            _compute_prefill_metadata_kernel[(1,)](
                pfx_gather_lens,
                seq_lens,
                query_start_loc,
                num_prefills,
                num_decodes,
                self.window_size,
                BLOCK_SIZE=triton.next_power_of_2(num_prefills),
            )

            result["prefill_seq_lens"] = seq_lens[num_decodes:]
            result["prefill_seq_lens_cpu"] = seq_lens_cpu[num_decodes:]
            result["prefill_gather_lens"] = pfx_gather_lens
            result["prefill_query_lens_cpu"] = (
                query_start_loc_cpu[num_decodes + 1 : num_decodes + num_prefills + 1]
                - query_start_loc_cpu[num_decodes : num_decodes + num_prefills]
            ).to(dtype=torch.int32)
            result["prefill_window_size"] = self.window_size
            result["prefill_max_model_len"] = self.max_model_len
            result["prefill_max_num_batched_tokens"] = self.max_num_batched_tokens

        return result


@triton.jit(do_not_specialize=["num_decode_tokens", "num_actual_tokens", "query_len"])
def _compute_grouped_swa_decode_kernel(
    descriptors_ptr,
    seq_lens_ptr,
    num_decode_tokens,
    num_actual_tokens,
    query_len,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    descriptor = descriptors_ptr + tl.program_id(1) * 8
    valid_ptr = tl.load(descriptor + 2).to(tl.pointer_type(tl.uint8))
    token_to_req_ptr = tl.load(descriptor + 3).to(tl.pointer_type(tl.int32))
    lens_ptr = tl.load(descriptor + 5).to(tl.pointer_type(tl.int32))
    offsets = tl.arange(0, TRITON_BLOCK_SIZE)

    # One extra program per group clears the entire persistent tail, including
    # tokens that disappeared when the batch shrank since the previous step.
    if token_idx == num_decode_tokens:
        for start in range(num_decode_tokens, MAX_TOKENS, TRITON_BLOCK_SIZE):
            tail = start + offsets
            safe_tail = tl.minimum(tail, MAX_TOKENS - 1)
            tl.store(lens_ptr + safe_tail, 0, mask=tail < MAX_TOKENS)
            tl.store(valid_ptr + safe_tail, 0, mask=tail < MAX_TOKENS)
            tl.store(token_to_req_ptr + safe_tail, 0, mask=tail < MAX_TOKENS)
        return

    slot_ptr = tl.load(descriptor).to(tl.pointer_type(tl.int64))
    slot = tl.load(slot_ptr + token_idx)
    is_valid = (token_idx < num_actual_tokens) & (slot >= 0)
    req_idx = token_idx // query_len
    tl.store(valid_ptr + token_idx, is_valid)
    tl.store(
        token_to_req_ptr + token_idx,
        tl.where(token_idx < num_actual_tokens, req_idx, 0),
    )
    if not is_valid:
        tl.store(lens_ptr + token_idx, 0)
        return

    # Eligibility guarantees query_len tokens per real request, the last of
    # which sits at seq_len - 1.
    seq_len = tl.load(seq_lens_ptr + req_idx)
    token_pos = seq_len - query_len + token_idx % query_len
    start_pos = tl.maximum(token_pos + 1 - WINDOW_SIZE, 0)
    swa_len = token_pos + 1 - start_pos
    tl.store(lens_ptr + token_idx, swa_len)
    table_ptr = tl.load(descriptor + 1).to(tl.pointer_type(tl.int32))
    indices_ptr = tl.load(descriptor + 4).to(tl.pointer_type(tl.int32))
    table_stride = tl.load(descriptor + 6).to(tl.int64)
    indices_stride = tl.load(descriptor + 7).to(tl.int64)
    for start in range(0, WINDOW_SIZE, TRITON_BLOCK_SIZE):
        offset = start + offsets
        pos = start_pos + offset
        # Keep masked address arithmetic within the token's own page.
        safe_pos = tl.minimum(pos, tl.maximum(token_pos, 0))
        block_number = tl.load(
            table_ptr + req_idx * table_stride + safe_pos // BLOCK_SIZE,
            mask=(offset < WINDOW_SIZE) & (offset < swa_len),
            other=0,
        )
        slot_id = block_number * BLOCK_SIZE + pos % BLOCK_SIZE
        slot_id = tl.where(offset < swa_len, slot_id, -1)
        tl.store(
            indices_ptr
            + token_idx * indices_stride
            + tl.minimum(offset, WINDOW_SIZE - 1),
            slot_id,
            mask=offset < WINDOW_SIZE,
        )


@triton.jit
def _compute_prefill_metadata_kernel(
    # Outputs
    prefill_gather_lens_ptr,
    # Inputs
    seq_lens_ptr,
    query_start_loc_ptr,
    num_prefills,
    num_decodes,
    window_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute prefill gather_lens in a single pass."""
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < num_prefills
    # SM12x + Triton 3.6 raises IMA on out-of-bounds address arithmetic for
    # masked-off lanes even though the load mask gates the actual read, so
    # clamp the offset. Caller guarantees num_prefills > 0.
    safe_offset = tl.minimum(offset, num_prefills - 1)

    seq_len = tl.load(seq_lens_ptr + num_decodes + safe_offset, mask=mask)
    qsl_start = tl.load(query_start_loc_ptr + num_decodes + safe_offset, mask=mask)
    qsl_end = tl.load(query_start_loc_ptr + num_decodes + safe_offset + 1, mask=mask)

    query_len = qsl_end - qsl_start
    prefix_len = seq_len - query_len
    gather_len = query_len + tl.minimum(prefix_len, window_size - 1)

    tl.store(prefill_gather_lens_ptr + offset, gather_len, mask=mask)


@triton.jit(do_not_specialize=["token_offset"])
def _compute_swa_indices_and_lens_kernel(
    swa_indices_ptr,
    swa_indices_stride,
    swa_lens_ptr,
    window_size,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    is_valid_token_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    token_offset,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    token_idx = pid + token_offset
    is_valid = tl.load(is_valid_token_ptr + token_idx)
    if not is_valid:
        tl.store(swa_lens_ptr + pid, 0)
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start

    seq_len = tl.load(seq_lens_ptr + req_idx)
    prefix_len = seq_len - query_len

    pos = prefix_len + token_idx - query_start
    start_pos = tl.maximum(pos - window_size + 1, 0)
    end_pos = pos + 1

    swa_len = end_pos - start_pos
    tl.store(swa_lens_ptr + pid, swa_len)

    for i in range(0, window_size, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)

        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + block_indices,
            mask=pos_offset < end_pos,
        )
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_size + block_offsets

        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(
            swa_indices_ptr + pid * swa_indices_stride + offset,
            slot_ids,
            mask=offset < window_size,
        )
