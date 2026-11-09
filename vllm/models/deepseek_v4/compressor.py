# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any, ClassVar, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.deepseek_v4.common.eager_graph import EagerSegmentGraph
from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    compress_norm_rope_store_triton,
)
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import MXFP4_BLOCK_SIZE
from vllm.models.deepseek_v4.common.ops.save_partial_states import (
    save_partial_states,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import defer_step_work
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.unified_kv.config import UnifiedKVConfig, get_unified_kv_config


class CompressorBackend(AttentionBackend):
    def __init__(self):
        super().__init__()

    @staticmethod
    def get_name() -> str:
        return "CompressorBackend"

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512, 1024]

    @staticmethod
    def get_builder_cls() -> type["CompressorMetadataBuilder"]:
        return CompressorMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        assert num_kv_heads == 1
        return (num_blocks, block_size, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3)
        return (0, 1, 2)


@dataclass
class CompressorMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int

    token_to_req_indices: torch.Tensor | None = None  # [num_tokens]
    query_start_loc: torch.Tensor | None = None  # [num_reqs + 1]


@triton.jit
def _clamp_block_tables_kernel(descriptors_ptr, BLOCK_SIZE: tl.constexpr):
    descriptor = descriptors_ptr + tl.program_id(0) * 4
    row = tl.program_id(1)
    if row >= tl.load(descriptor + 2).to(tl.int64):
        return
    table_ptr = tl.load(descriptor).to(tl.pointer_type(tl.int32))
    row_ptr = table_ptr + row * tl.load(descriptor + 1).to(tl.int64)
    num_cols = tl.load(descriptor + 3).to(tl.int64)
    for start in range(0, num_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_cols
        values = tl.load(row_ptr + offsets, mask=mask)
        tl.store(row_ptr + offsets, tl.maximum(values, 0), mask=mask)


# (data_ptr, row stride, rows, cols) of each table -> device descriptors.
_CLAMP_DESCRIPTORS: dict[tuple, torch.Tensor] = {}


def _clamp_block_tables(tables: list[torch.Tensor]) -> None:
    """``clamp_(min=0)`` on every row-contiguous int32 table in one launch."""
    if any(
        not t.is_cuda or t.dtype != torch.int32 or t.dim() != 2 or t.stride(1) != 1
        for t in tables
    ):
        for table in tables:
            table.clamp_(min=0)
        return
    key = tuple({(t.data_ptr(), t.stride(0), t.shape[0], t.shape[1]) for t in tables})
    descriptors = _CLAMP_DESCRIPTORS.get(key)
    if descriptors is None:
        if len(_CLAMP_DESCRIPTORS) >= 16:
            _CLAMP_DESCRIPTORS.clear()
        descriptors = torch.tensor(key, dtype=torch.uint64).to(tables[0].device)
        _CLAMP_DESCRIPTORS[key] = descriptors
    _clamp_block_tables_kernel[(len(key), max(rows for _, _, rows, _ in key))](
        descriptors, BLOCK_SIZE=1024
    )


class CompressorMetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    # Packed compressor groups of the same spec differ only in block table
    # and slot mapping; the token->request map is shared per step.
    supports_update_block_table = True
    steady_decode_refresh_writes_block_table = True
    steady_decode_refresh_multi_layout = True
    # (query_start_loc_cpu, num_reqs, pinned token->request map) of the
    # latest build. Builders of different specs in one step see the same
    # query_start_loc_cpu object, so its identity keys the step.
    _host_token_to_req: ClassVar[tuple[torch.Tensor, int, torch.Tensor] | None] = None
    # The host map last uploaded into this builder's token_to_req_indices.
    _token_to_req_src: torch.Tensor | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.kv_cache_spec, SlidingWindowMLASpec | MLAAttentionSpec)
        mla_spec = cast(SlidingWindowMLASpec | MLAAttentionSpec, self.kv_cache_spec)
        self.block_size = mla_spec.block_size

        self.token_to_req_indices = torch.zeros(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=self.device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CompressorMetadata:
        if common_attn_metadata.block_table_by_layer is not None:
            common_attn_metadata = common_attn_metadata.for_layer(self.layer_names[0])
        x = self._token_to_req_host(
            common_attn_metadata.query_start_loc_cpu, common_attn_metadata.num_reqs
        )
        token_to_req_indices = self.token_to_req_indices[: x.shape[0]]
        token_to_req_indices.copy_(x, non_blocking=True)
        self._token_to_req_src = x
        return CompressorMetadata(
            block_table=common_attn_metadata.block_table_tensor.clamp_(min=0),
            slot_mapping=common_attn_metadata.slot_mapping,
            block_size=self.block_size,
            token_to_req_indices=token_to_req_indices,
            query_start_loc=common_attn_metadata.query_start_loc,
        )

    @staticmethod
    def _token_to_req_host(
        query_start_loc_cpu: torch.Tensor, num_reqs: int
    ) -> torch.Tensor:
        cached = CompressorMetadataBuilder._host_token_to_req
        if (
            cached is not None
            and cached[0] is query_start_loc_cpu
            and cached[1] == num_reqs
        ):
            return cached[2]
        query_lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        x = torch.repeat_interleave(torch.arange(num_reqs), query_lens)
        # An equal map keeps its object, so per-builder uploads can be skipped.
        if cached is not None and torch.equal(cached[2], x):
            x = cached[2]
        else:
            x = x.pin_memory()
        CompressorMetadataBuilder._host_token_to_req = (
            query_start_loc_cpu,
            num_reqs,
            x,
        )
        return x

    def update_block_table(
        self,
        metadata: CompressorMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> CompressorMetadata:
        """Reuse the cached metadata with this group's table and slots.

        The cached metadata comes from a packed group of the same spec in the
        same step, so its token->request map is identical to this group's and
        is reused without the per-build pinned allocation.
        """
        return CompressorMetadata(
            block_table=blk_table.clamp_(min=0),
            slot_mapping=slot_mapping,
            block_size=self.block_size,
            token_to_req_indices=metadata.token_to_req_indices,
            query_start_loc=metadata.query_start_loc,
        )

    def supports_steady_decode_refresh(self, metadata: CompressorMetadata) -> bool:
        cls = type(self)
        return (
            cls.build is CompressorMetadataBuilder.build
            and cls.update_block_table is CompressorMetadataBuilder.update_block_table
        )

    def refresh_steady_decode(
        self,
        metadata: CompressorMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        step_objects: dict[tuple[str, int], Any],
    ) -> CompressorMetadata | None:
        """Re-clamp the block table; the token->request map is unchanged.

        The clamps of all groups run as one launch after the last group. The
        builder owning the map re-uploads it if another layout overwrote it.
        """
        token_to_req_indices = metadata.token_to_req_indices
        if token_to_req_indices.data_ptr() == self.token_to_req_indices.data_ptr():
            cm = common_attn_metadata
            x = self._token_to_req_host(cm.query_start_loc_cpu, cm.num_reqs)
            if x is not self._token_to_req_src:
                if x.shape[0] != token_to_req_indices.shape[0]:
                    return None
                token_to_req_indices.copy_(x, non_blocking=True)
                self._token_to_req_src = x
        defer_step_work(step_objects, _clamp_block_tables, metadata.block_table)
        return CompressorMetadata(
            block_table=metadata.block_table,
            slot_mapping=metadata.slot_mapping,
            block_size=self.block_size,
            token_to_req_indices=metadata.token_to_req_indices,
            query_start_loc=metadata.query_start_loc,
        )


def c4_state_block_size(
    *,
    cache_block_size: int,
    fp8_ds_mla_layout: bool,
    state_dim: int,
    unified_kv_config: UnifiedKVConfig,
) -> int:
    """Return the C4 compressor state cache block size (original-token slots).

    The block size follows the actual C4A main page (which shrinks with
    UNIFIED_KV_CSA_STORAGE_PAGE_SIZE), bounded below by the legacy page64
    granularity of 4:

    - storage page 64 (default): main page 37440B -> 37440 // 8192 = 4
    - storage page 32/16: max(4, 19008 // 8192, 9792 // 8192) -> 4

    The lower bound is what the shared BlockPool can actually sustain: state
    block size B makes one prefill chunk of T tokens pin ~(T + window) / B
    global block ids, and every id reserves the full packed block stride, so
    shrinking B below 4 inflates block-id demand past the pool budget (the
    state page then exceeds every MLA page and packs into its own bucket via
    the grouping fallback instead of sharing the C4A bucket).

    The plain (non-fp8_ds_mla) contiguous layout keeps the legacy block size
    of 4, where state pages evenly divide the contiguous KV pages instead.
    """
    if not fp8_ds_mla_layout:
        return 4
    main_block_size = unified_kv_config.csa_main_block_size_for(cache_block_size)
    # Mirrors MLAAttentionSpec page math for deepseek_v4 fp8_ds_mla:
    # (block_size // compress_ratio) * 584 bytes, padded to 576B alignment.
    main_page_size_bytes = round_up((main_block_size // 4) * 584, 576)
    state_slot_bytes = state_dim * torch.float32.itemsize
    return max(4, main_page_size_bytes // state_slot_bytes)


class CompressorStateCache(torch.nn.Module, AttentionLayerBase):
    def __init__(
        self,
        state_dim: int,
        dtype: torch.dtype,
        compress_ratio: int,
        prefix: str,
        derive_from_c4a_main_page: bool = False,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.dtype = dtype
        self.prefix = prefix
        self.kv_cache = torch.tensor([])
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        assert self.dtype == torch.float32
        assert compress_ratio in [4, 128]
        self.compress_ratio = compress_ratio
        # Only the C4A main compressor (not the head_dim=128 indexer
        # compressor) packs its state pages with the C4A main KV pages and
        # derives its block size from the actual C4A main page.
        self.derive_from_c4a_main_page = derive_from_c4a_main_page
        coff = 1 + (compress_ratio == 4)
        self.sliding_window = coff * compress_ratio

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # fp8_ds_mla is the UE8M0 paged layout and needs 576B alignment. Plain
        # full-cache rows share state pages with contiguous KV pages, so padding
        # would break page matching.
        uses_fp8_ds_mla_layout = vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
        # Block size is constrained by tensor sharing between compressor states
        # and KV blocks in the packed layout: a state page must not exceed the
        # page it is packed with. Resolve it here (not in __init__) so the
        # derivation sees the final backend block size, which the platform
        # only settles after model construction. The C4A main state geometry
        # follows the actual C4A main page (which shrinks with
        # UNIFIED_KV_CSA_STORAGE_PAGE_SIZE); the indexer C4 state keeps 4 and
        # the C128 state keeps 8.
        if self.compress_ratio == 4:
            if self.derive_from_c4a_main_page:
                block_size = c4_state_block_size(
                    cache_block_size=vllm_config.cache_config.block_size,
                    fp8_ds_mla_layout=uses_fp8_ds_mla_layout,
                    state_dim=self.state_dim,
                    unified_kv_config=get_unified_kv_config(),
                )
            else:
                block_size = 4
        elif self.compress_ratio == 128:
            block_size = 8
        else:
            raise ValueError(f"Invalid compress ratio: {self.compress_ratio}")
        return SlidingWindowMLASpec(  # only has one vector instead of K + V
            block_size=block_size,
            num_kv_heads=1,
            head_size=self.state_dim,
            dtype=self.dtype,
            sliding_window=self.sliding_window,
            alignment=576 if uses_fp8_ds_mla_layout else None,
            carry_window_only=envs.VLLM_DSV4_COMPRESSOR_HALO,
        )

    def forward(self): ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return CompressorBackend


class DeepseekCompressor(nn.Module):
    """DeepSeek V4 KV/score compressor.

    Owns the linear / norm / state-cache / ape state and the shared forward
    prologue (kv/score split, save_partial_states launch). The
    compress → norm → RoPE → store step is dispatched to a triton kernel
    (``compress_norm_rope_store_triton``) by default, except for the NVIDIA
    head_dim=128 indexer path which uses the cutedsl kernel
    (``compress_norm_rope_store_cutedsl``) for better performance.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        compress_ratio: int,
        hidden_size: int,
        head_dim: int,
        rotate: bool = False,
        prefix: str = "",
        k_cache_prefix="",
        use_fp4_cache: bool = False,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.rotate = rotate
        self.prefix = prefix
        self.k_cache_prefix = k_cache_prefix
        self.use_fp4_cache = use_fp4_cache

        config = vllm_config.model_config.hf_config
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.rms_norm_eps = config.rms_norm_eps
        self.device = current_platform.device_type
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len

        self.overlap = compress_ratio == 4
        self.coff = 1 + self.overlap

        state_dtype = torch.float32
        self.ape = nn.Parameter(
            torch.empty(
                (compress_ratio, self.coff * self.head_dim),
                dtype=state_dtype,
                device=self.device,
            ),
            requires_grad=False,
        )

        self.fused_wkv_wgate = MergedColumnParallelLinear(
            self.hidden_size,
            [self.coff * self.head_dim, self.coff * self.head_dim],
            bias=False,
            return_bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.fused_wkv_wgate",
        )
        self.norm = RMSNorm(self.head_dim, self.rms_norm_eps)

        self.state_cache = CompressorStateCache(
            state_dim=2 * self.coff * self.head_dim,  # kv_state + score_state
            dtype=state_dtype,
            compress_ratio=compress_ratio,
            prefix=f"{prefix}.state_cache",
            # Only the C4A main compressor (head_dim 512, not the head_dim 128
            # indexer compressor) packs its state pages with the C4A main KV.
            derive_from_c4a_main_page=compress_ratio == 4 and self.head_dim == 512,
        )

        # Save reference to static_forward_context for forward-time KV cache lookup.
        # get_current_vllm_config() is only available during __init__, not forward.
        self._static_forward_context = (
            vllm_config.compilation_config.static_forward_context
        )

        # Lazy CUDA-graph capture for the kernel section of forward: the two
        # launches cost ~120us of host time per call eagerly.
        self._eager_graph = EagerSegmentGraph(f"{prefix}.compressor")
        self._halo = envs.VLLM_DSV4_COMPRESSOR_HALO

        if self.head_dim == 512:
            assert not use_fp4_cache, (
                "MXFP4 cache is only supported for indexer (head=128)"
            )
            self._quant_block = 64
            self._token_stride = self.nope_head_dim + self.rope_head_dim * 2
            self._scale_dim = self.nope_head_dim // 64 + 1  # 7 real + 1 pad
        elif self.head_dim == 128:
            if use_fp4_cache:
                self._quant_block = MXFP4_BLOCK_SIZE
                self._token_stride = self.head_dim // 2
                self._scale_dim = self.head_dim // MXFP4_BLOCK_SIZE
            else:
                self._quant_block = 128
                self._token_stride = self.head_dim
                self._scale_dim = 4  # single float32 scale
        else:
            raise ValueError(
                f"Unsupported head_dim for fused quant+cache: {self.head_dim}"
            )

    def forward(
        self,
        # [num_tokens, 2 * self.coff * self.head_dim]
        kv_score: torch.Tensor,
        # [num_tokens]
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        # Get the metadata and handle dummy profiling run.
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return

        state_metadata = cast(
            CompressorMetadata, attn_metadata[self.state_cache.prefix]
        )
        token_to_req_indices = state_metadata.token_to_req_indices
        slot_mapping = state_metadata.slot_mapping
        num_actual = slot_mapping.shape[0]
        block_table = state_metadata.block_table
        block_size = state_metadata.block_size

        # [num_blocks, block_size, kv_dim+score_dim], where kv_dim == score_dim
        state_cache = self.state_cache.kv_cache
        # kv_state stored in first half, score_state stored in second half
        state_width = state_cache.shape[-1] // 2
        pdl_kwargs = (
            {}
            if current_platform.is_rocm() or current_platform.is_xpu()
            else {"launch_pdl": False}
        )

        cos_sin_cache = rotary_emb.cos_sin_cache
        k_cache_metadata = cast(Any, attn_metadata[self.k_cache_prefix])
        k_cache_layer = self._static_forward_context[self.k_cache_prefix]
        kv_cache = k_cache_layer.kv_cache

        # Plain-row V4 reads a contiguous bf16 / per-tensor fp8 cache row; the
        # fp8_ds_mla path uses the UE8M0 paged uint8 layout.
        store_full_kv = self.head_dim == 512 and kv_cache.dtype != torch.uint8
        store_full_fp8 = kv_cache.dtype == torch.float8_e4m3fn
        fp8_scale = (
            getattr(k_cache_layer, "_flashinfer_fp8_kv_scale", None)
            if store_full_fp8
            else None
        )

        # cutedsl (head=512) accepts the full-cache flags; triton (indexer/AMD)
        # does not, so the two callables have different signatures.
        compress_norm_rope_store_fn: Any
        if current_platform.is_cuda() and self.head_dim == 512:
            from .nvidia.ops.sparse_attn_compress_cutedsl import (
                compress_norm_rope_store_cutedsl,
            )

            # head=512 on CUDA always uses cutedsl, for both the fp8_ds_mla
            # layout and the plain full-cache layout. The full-cache flags
            # are consumed only here.
            compress_norm_rope_store_fn = compress_norm_rope_store_cutedsl
            extra_kwargs: dict[str, Any] = dict(
                store_full_kv=store_full_kv,
                store_full_fp8=store_full_fp8,
                fp8_scale=fp8_scale,
            )
        else:
            # Indexer path (head_dim == 128) or non-CUDA GPUs (AMD, XPU, etc.).
            compress_norm_rope_store_fn = compress_norm_rope_store_triton
            extra_kwargs = {}

        halo = self._halo
        if halo:
            extra_kwargs["query_start_loc"] = state_metadata.query_start_loc
            extra_kwargs["ape"] = self.ape

        def _run_kernels(
            kv_score_: torch.Tensor,
            positions_: torch.Tensor,
            slot_mapping_: torch.Tensor,
            block_table_: torch.Tensor,
            token_to_req_: torch.Tensor,
            state_cache_: torch.Tensor,
            kv_cache_: torch.Tensor,
            k_slot_mapping_: torch.Tensor,
            *halo_inputs_: torch.Tensor,
        ) -> None:
            # k_slot_mapping_ and the halo inputs (query_start_loc, ape) are only
            # address-verified by the grapher; the launchers read them through
            # k_cache_metadata and extra_kwargs.
            del k_slot_mapping_, halo_inputs_
            # Each of shape [num_tokens, coff * self.head_dim]
            # input bf16, output are fp32
            kv, score = kv_score_.split(
                [self.coff * self.head_dim, self.coff * self.head_dim], dim=-1
            )

            # Store the KV and score (with fused APE addition) in the state.
            # NOTE: PDL is disabled — both this kernel and the compress kernels
            # below depend on preceding kernel outputs (kv/score from the cublas
            # GEMM; state_cache from this kernel) but neither emits/waits on PDL
            # grid dependency primitives, so launch_pdl=True caused a
            # read-after-write race and non-deterministic output.
            save_partial_states(
                kv=kv,
                score=score,
                ape=self.ape,
                positions=positions_,
                state_cache=state_cache_,
                slot_mapping=slot_mapping_,
                block_size=block_size,
                state_width=state_width,
                compress_ratio=self.compress_ratio,
                pdl_kwargs=pdl_kwargs,
                skip_null_block=halo,
            )

            # Fused: compress → RMSNorm → RoPE → FP8 quant → KV cache write.
            # RoPE requirements (kernel applies forward GPT-J style rotation):
            # - is_neox_style=False (interleaved pairs, NOT split-half)
            # - cos_sin_cache layout: [max_pos, rope_head_dim] with first half
            #   cos, second half sin (per-pair, length rope_head_dim // 2 each)
            # - applied to LAST rope_head_dim elements of head_dim
            # - position used: (positions // compress_ratio) * compress_ratio
            compress_norm_rope_store_fn(
                state_cache=state_cache_,
                num_actual=num_actual,
                token_to_req_indices=token_to_req_,
                positions=positions_,
                slot_mapping=slot_mapping_,
                block_table=block_table_,
                block_size=block_size,
                state_width=state_width,
                cos_sin_cache=cos_sin_cache,
                kv_cache=kv_cache_,
                k_cache_metadata=k_cache_metadata,
                pdl_kwargs=pdl_kwargs,
                head_dim=self.head_dim,
                rope_head_dim=self.rope_head_dim,
                compress_ratio=self.compress_ratio,
                overlap=self.overlap,
                use_fp4_cache=self.use_fp4_cache,
                rms_norm_weight=self.norm.weight,
                rms_norm_eps=self.rms_norm_eps,
                quant_block=self._quant_block,
                token_stride=self._token_stride,
                scale_dim=self._scale_dim,
                kv_score=kv_score_ if halo else None,
                **extra_kwargs,
            )

        inputs = [
            kv_score,
            positions,
            slot_mapping,
            block_table,
            token_to_req_indices,
            state_cache,
            kv_cache,
            k_cache_metadata.slot_mapping,
        ]
        if halo:
            inputs += [state_metadata.query_start_loc, self.ape]
        self._eager_graph.run(
            num_actual,
            inputs,
            _run_kernels,
            # Only kv_score is a fresh GEMM output; the rest are persistent
            # runner/cache/module buffers verified by address.
            staged=[True] + [False] * (len(inputs) - 1),
        )
