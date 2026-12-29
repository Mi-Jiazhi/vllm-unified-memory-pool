# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.compilation.layout_graph import LayoutGraphCache
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    get_mla_dims,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import is_quantized_kv_cache, np_to_pinned_tensor
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    SparseMLAAttentionImpl,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.backends.utils import (
    defer_step_work,
    replace_metadata,
    reshape_attn_output_for_spec_decode,
    reshape_query_for_spec_decode,
    split_decodes_and_prefills,
    split_prefill_chunks,
)
from vllm.v1.attention.ops.flashmla import (
    FlashMLASchedMeta,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.policy import is_sparse_main_spec
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer
    from vllm.v1.unified_kv.sparse_mla_split import (
        SparseMLAUnifiedKVDecoder,
        SparseMLAUnifiedKVMetadata,
    )

logger = init_logger(__name__)

# Set UNIFIED_KV_SPLIT_EARLY_FETCH=0 to publish the split decode's fetch only
# once the query is ready (after the Q absorption and concat).
_UKV_EARLY_FETCH = os.environ.get("UNIFIED_KV_SPLIT_EARLY_FETCH", "1") == "1"
# Replay the split decode's Q absorption and V up-projection as layout graphs.
_UKV_DECODE_GRAPHS = os.environ.get("UNIFIED_KV_MLA_DECODE_GRAPHS", "1") == "1"
# Record both inside the split decode's segment graph instead of their own.
_UKV_FUSED_SEGMENT = os.environ.get("UNIFIED_KV_MLA_FUSED_SEGMENT", "1") == "1"

# (step key, batch-shaped decode metadata) of the step's first partial-residency
# group build; see FlashMLASparseMetadataBuilder.build.
# (step key, batch-shaped decode metadata) of the step's first partial-residency
# group build; see FlashMLASparseMetadataBuilder.build.
_unified_kv_step_shared: tuple[tuple, tuple] | None = None
# Track last written query_start_loc tuple per backing storage ptr of
# req_id_per_token_buffer across builds and multi-layout steady refreshes.
_req_id_storage_layout: dict[int, tuple[int, ...]] = {}

# For FP8 sparse attention we have two implementations:
# 1. Mixed batch mode: use the FP8 decode kernel for both prefill and decode this is
#    done by treating all tokens as single batch.
# 2. Separate prefill and decode mode: use the BF16 prefill kernel for prefill
#    (upconverting the FP8 cache to BF16 then calling the prefill kernel) and using
#    the FP8 decode kernel for decode.
# Currently we use #1 when the number of heads per rank is low (i.e. TP) since the BF16
# prefill kernel requires padding the number of heads to 128 while the decode does not
# so when the per ranke head count is below MIN_HEADS_FOR_BF16_PREFILL we use the mixed
# batch mode (#2).
MIN_HEADS_FOR_BF16_PREFILL = 32

"""
NOTE: FlashMLA Sparse uses an fp8 cache with the following format

For DeepSeek V3.2, in the "FP8 with scale" format, each token's KV cache is 656
Bytes, structured as:
-   **First 512 bytes:** The "quantized NoPE" part, containing 512
    `float8_e4m3` values.
-   **Next 16 bytes:** Scale factors, containing 4 `float32` values.
    The first `float32` is the scale for the first 128 `float8_e4m3` values,
    the second for the next 128, and so on.
-   **Last 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.

For DeepSeek V4, in the "FP8 with scale" format, each token's KV cache is 584
Bytes, structured as:
-   **First 448 bytes:** The "quantized NoPE" part, containing 448
    `float8_e4m3` values.
-   **Next 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.
-   **Last 8 bytes:** Scale factors, containing 7 `ue8m0` values + 1B pad.
    The first `ue8m0` is the scale for the first 64 `float8_e4m3` values,
    the second for the next 64, and so on.
"""


class FlashMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]
    # Unified KV decode splits remote selections into a staging-backed pass.
    supports_unified_kv_remote_blocks: ClassVar[bool] = True

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [16, 32, 64]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 64

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["FlashMLASparseMetadataBuilder"]:
        return FlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[SparseMLAAttentionImpl[Any]]:
        return FlashMLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V3.2 layout: 512 NoPE + 64 RoPE = 576.
        return [576]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [9, 10]

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,  # assumed to be 1 for MLA
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if cache_dtype_str == "fp8_ds_mla":
            # V3.2 main MLA: 656-byte custom storage format. See module docstring.
            return (num_blocks, block_size, 656)
        else:
            return (num_blocks, block_size, head_size)


@dataclass
class FlashMLASparseMetadata(AttentionMetadata):
    num_reqs: int
    max_query_len: int
    max_seq_len: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor

    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    block_size: int = 64
    topk_tokens: int = 2048

    @dataclass
    class FP8KernelMetadata:
        scheduler_metadata: FlashMLASchedMeta
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor

    @dataclass
    class FP8SeparatePrefillDecode:
        @dataclass
        class Decode:
            seq_lens: torch.Tensor
            kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata"
            decode_query_len: int  # needed for reshape in spec decode

        @dataclass
        class Prefill:
            # Sequence lengths (context + query) for prefill requests
            # Shape: [num_prefill_reqs]
            seq_lens: torch.Tensor

            # Request ID for each token: -1 for decode tokens, request index
            # (0, 1, 2, ...) for prefill tokens.
            # Shape: [num_actual_tokens]
            request_ids: torch.Tensor

            # Workspace start offsets for all prefill requests
            # Shape: [num_prefill_reqs], adjusted in-place per chunk to be
            # 0-indexed within each chunk. Used to map prefill tokens to workspace
            # offsets in convert_logical_index_to_physical_index
            workspace_starts: torch.Tensor

            @dataclass
            class Chunk:
                """Metadata for a chunk of prefill requests.

                Prefill requests may be chunked to fit within the fixed workspace size.
                """

                seq_lens: torch.Tensor
                tokens_slice: slice
                block_table: torch.Tensor
                req_start_idx: int
                workspace_starts: torch.Tensor
                chunk_tot_seqlen: int

            chunks: list[Chunk]

        num_prefills: int = 0
        num_decodes: int = 0
        num_prefill_tokens: int = 0
        num_decode_tokens: int = 0

        decode: Decode | None = None
        prefill: Prefill | None = None

    fp8_extra_metadata: FP8SeparatePrefillDecode | FP8KernelMetadata | None = None
    fp8_use_mixed_batch: bool = False
    # Set on Unified KV consumer partial layers: decode runs the split path.
    unified_kv: "SparseMLAUnifiedKVMetadata | None" = None


def get_prefill_workspace_size(max_model_len: int):
    explicit = int(os.environ.get("VLLM_FLASHMLA_PREFILL_WORKSPACE_TOKENS", "0") or 0)
    if explicit > 0:
        return max(max_model_len, explicit)
    mult = int(os.environ.get("VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT", "5") or 5)
    # NOTE(Lucas): 5 is a magic number for controlling the prefill buffer size.
    # May be tuned later.
    # Memory usage: mult * max_model_len * 576 * 2 bytes
    #   Example: DeepSeek-V3.2 with max_model_len=163840 ->
    #            5 * 163840 * 576 * 2 = ~900 MB
    # This fits nicely below the typical MoE workspace size of >2GB so this is "free"
    return max_model_len * max(1, mult)


# Under Unified KV every sparse MLA layer is its own KV cache group, and each
# group builds from the step's one query_start_loc_cpu tensor.
_req_id_per_token_memo: tuple[torch.Tensor, torch.Tensor] | None = None


def _req_id_per_token_host(query_start_loc_cpu: torch.Tensor) -> torch.Tensor:
    """Pinned per-token request index, computed once per step."""
    global _req_id_per_token_memo
    memo = _req_id_per_token_memo
    if memo is not None and memo[0] is query_start_loc_cpu:
        return memo[1]
    starts = np.asarray(query_start_loc_cpu, dtype=np.int32)
    seg_lengths = np.diff(starts)
    req_id_per_token = np_to_pinned_tensor(
        np.repeat(np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths)
    )
    _req_id_per_token_memo = (query_start_loc_cpu, req_id_per_token)
    return req_id_per_token


class FlashMLASparseMetadataBuilder(AttentionMetadataBuilder[FlashMLASparseMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_stacked_family_build: ClassVar[bool] = True
    stacked_view_takes_step_objects: ClassVar[bool] = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.layer_names = layer_names
        cache_config = vllm_config.cache_config
        self.kv_cache_spec = kv_cache_spec
        self.model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        self.device = device

        # Classify single-token queries (plus num_speculative_tokens via
        # supports_spec_as_decode=True) as decodes; longer queries go to
        # prefill.
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

        sm_count = num_compute_units(device.index)

        self.num_heads = self.model_config.get_num_attention_heads(parallel_config)
        self.mla_dims = get_mla_dims(self.model_config)
        # FP8 decode kernel only supports h_q = 64 or 128, so we need to pad
        self.fp8_decode_padded_heads = (
            FlashMLASparseImpl._compute_fp8_decode_padded_heads(self.num_heads)
        )

        self.topk_tokens = vllm_config.model_config.hf_text_config.index_topk
        self.use_fp8_kv_cache = cache_config.cache_dtype == "fp8_ds_mla"
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        # Shape: [max_num_seqs], all elements = topk_tokens (constant for full-CG)
        self.topk_tokens_tensor = torch.full(
            (max_num_seqs,), self.topk_tokens, device=device, dtype=torch.int32
        )
        # Shape: [max_num_seqs], all elements = max_model_len
        self.max_model_len_tensor = torch.full(
            (max_num_seqs,),
            self.model_config.max_model_len,
            device=device,
            dtype=torch.int32,
        )
        # this is ignored by `flash_mla_with_kvcache` if indices not None
        self.dummy_block_table = torch.empty(
            (max_num_seqs, 1), dtype=torch.int32, device=self.device
        )

        # Equation taken from FlashMLA/csrc/api/sparse_decode.h
        # For sparse FP8 decode, the formula depends on architecture:
        # - SM90 (Hopper): num_sm_parts = num_sms / s_q / (h_q/64)
        # - SM100 (Blackwell head64/head64x2): num_sm_parts = num_sms / s_q
        # - SM100 (Blackwell head128): num_sm_parts = num_sms / s_q / 2
        # For max buffer size, use s_q = 1 (the case that produces largest output)
        # Use padded head count since that's what will be passed to the kernel
        h_q = self.fp8_decode_padded_heads
        if current_platform.is_device_capability_family(100):
            # SM100 head64 or head64x2 uses full SM count
            max_num_sm_parts = sm_count
        else:
            # SM90 uses h_q/64 divisor
            max_num_sm_parts = sm_count // max(1, h_q // 64)
        self.tile_scheduler_metadata_buffer = torch.empty(
            # TileSchedulerMetaDataSize = 8
            # see: FlashMLA/csrc/params.h
            (max_num_sm_parts, 8),
            dtype=torch.int32,
            device=device,
        )
        # Sized for per-request batching (num_decodes + 1)
        self.num_splits_buffer = torch.empty(
            (max_num_seqs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.req_id_per_token_buffer = torch.empty(
            (vllm_config.scheduler_config.max_num_batched_tokens,),
            dtype=torch.int32,
            device=device,
        )
        # Layout tuple (num_reqs, max_query_len) currently written in
        # req_id_per_token_buffer; updated on build and multi-layout refresh.
        self._req_id_per_token_layout: tuple[int, int] | None = None
        # Cached FP8KernelMetadata by num_tokens so repeated drafter builds
        # reuse initialized FlashMLASchedMeta (skipping get_mla_metadata_kernel).
        self._fp8_mixed_meta_cache: dict[
            int, FlashMLASparseMetadata.FP8KernelMetadata
        ] = {}
        self.unified_kv_split = (
            get_unified_kv_config().split_attention_enabled
            and is_sparse_main_spec(kv_cache_spec)
        )
        if self.unified_kv_split:
            self.is_valid_token_buffer = torch.zeros(
                (vllm_config.scheduler_config.max_num_batched_tokens,),
                dtype=torch.bool,
                device=device,
            )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> FlashMLASparseMetadata:
        # Capture runs carry no live requests or fetchable pages.
        global _unified_kv_step_shared
        _unified_kv_step_shared = None
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        _unified_kv_step_shared = None
        metadata.unified_kv = None
        return metadata

    def _step_shared_key(self, cm: CommonAttentionMetadata) -> tuple:
        return (
            cm.query_start_loc_cpu,
            cm.seq_lens,
            cm.num_actual_tokens,
            self.topk_tokens,
            self.fp8_decode_padded_heads,
            self.use_fp8_kv_cache,
        )

    def _shared_decode_metadata(self, cm: CommonAttentionMetadata) -> tuple | None:
        """This step's batch-shaped metadata if another partial group built it."""
        memo = _unified_kv_step_shared
        if memo is None:
            return None
        key = self._step_shared_key(cm)
        if len(memo[0]) != len(key) or not all(
            a is b if isinstance(a, torch.Tensor) else a == b
            for a, b in zip(memo[0], key)
        ):
            return None
        return memo[1]

    def _build_fp8_mixed_decode_prefill(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> "FlashMLASparseMetadata.FP8KernelMetadata":
        """Build FP8 metadata treating all tokens as one mixed batch.

        This matches main branch's approach and avoids the BF16 prefill kernel
        which has head padding overhead when num_heads is small (high TP case).
        """
        num_tokens = common_attn_metadata.num_actual_tokens
        cached = self._fp8_mixed_meta_cache.get(num_tokens)
        if cached is not None:
            return cached

        # Use padded head count since that's what the kernel will see
        padded_heads = self.fp8_decode_padded_heads

        # Build metadata for all tokens as a single batch
        scheduler_metadata, _ = get_mla_metadata(
            cache_seqlens=self.topk_tokens_tensor[:1],  # Single batch
            num_q_tokens_per_head_k=num_tokens * padded_heads,
            topk=self.topk_tokens,
            num_heads_q=padded_heads,
            num_heads_k=1,
            is_fp8_kvcache=True,
        )

        fp8_metadata = FlashMLASparseMetadata.FP8KernelMetadata(
            scheduler_metadata=scheduler_metadata,
            cache_lens=self.max_model_len_tensor[:1],
            dummy_block_table=self.dummy_block_table[:1],
        )
        if len(self._fp8_mixed_meta_cache) < 64:
            self._fp8_mixed_meta_cache[num_tokens] = fp8_metadata

        return fp8_metadata

    def _build_fp8_separate_prefill_decode(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        req_id_per_token: torch.Tensor | None = None,
    ) -> "FlashMLASparseMetadata.FP8SeparatePrefillDecode":
        num_tokens = common_attn_metadata.num_actual_tokens

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold or 1,
                require_uniform=True,
            )
        )

        FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
        fp8_metadata = FP8Meta(
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
        )

        # Extract prefill sequence lengths (context + query, not just query)
        # Decode requests come first in the batch, prefill requests follow
        prefill_seq_lens = None
        prefill_request_id = None
        prefill_workspace_starts = None
        prefill_chunks = None

        # For pure decode batches, prefill_request_id will be None
        # For mixed batches, it will have -1 for decode and request_id for prefill
        if num_prefills > 0:
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below), so no D2H sync is needed.
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            seq_lens = common_attn_metadata.seq_lens
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

            prefill_seq_lens_cpu = seq_lens_cpu[num_decodes:]
            prefill_seq_lens = seq_lens[num_decodes:]

            # Build prefill_request_id: -1 for decode, request index for
            # prefill. Reuse req_id_per_token directly on pure-prefill batches
            # to avoid per-request GPU fill_ kernel launches.
            if req_id_per_token is not None and num_decodes == 0:
                prefill_request_id = req_id_per_token
            elif req_id_per_token is not None:
                prefill_request_id = torch.where(
                    req_id_per_token >= num_decodes,
                    req_id_per_token - num_decodes,
                    -1,
                )
            else:
                prefill_request_id = torch.full(
                    (num_tokens,), -1, dtype=torch.int32, device=self.device
                )
                for req_idx in range(num_prefills):
                    global_req_idx = num_decodes + req_idx
                    req_query_start = query_start_loc_cpu[global_req_idx]
                    req_query_end = query_start_loc_cpu[global_req_idx + 1]
                    prefill_request_id[req_query_start:req_query_end] = req_idx

            # will be adjusted by chunk loop
            prefill_workspace_starts_cpu = torch.zeros(
                num_prefills, dtype=torch.int32, pin_memory=True
            )
            prefill_workspace_starts_cpu[1:] = torch.cumsum(
                prefill_seq_lens_cpu[:-1], dim=0
            )
            # populated by non-blocking copy after prefill_workspace_starts_cpu is
            # updated by each chunk
            prefill_workspace_starts = torch.empty(
                num_prefills, dtype=torch.int32, device=self.device
            )

            # Chunk prefill requests to fit within workspace size
            max_prefill_buffer_size = get_prefill_workspace_size(
                self.vllm_config.model_config.max_model_len
            )
            chunk_bounds = split_prefill_chunks(
                prefill_seq_lens_cpu, max_prefill_buffer_size
            )

            prefill_chunks = []
            for chunk_start, chunk_end in chunk_bounds:
                # Adjust workspace_starts in-place per chunk to be
                # 0-indexed within each chunk
                # Example: seq_lens=[10,15,20,5], chunks=[[0,2],[2,4]]
                #   Initial: workspace_starts=[0,10,25,45]
                #   After:   workspace_starts=[0,10,0,20]
                #           (chunk 0 starts at 0, chunk 1 starts at 0)
                offset = prefill_workspace_starts_cpu[chunk_start].item()
                prefill_workspace_starts_cpu[chunk_start:chunk_end] -= offset

                chunk_seq_lens = prefill_seq_lens[chunk_start:chunk_end]
                chunk_tot_seqlen = prefill_seq_lens_cpu[chunk_start:chunk_end].sum()
                token_start = query_start_loc_cpu[num_decodes + chunk_start].item()
                token_end = query_start_loc_cpu[num_decodes + chunk_end].item()
                tokens_slice = slice(token_start, token_end)

                # Create chunk view of gpu tensor
                chunk_workspace_starts = prefill_workspace_starts[chunk_start:chunk_end]
                chunk_block_table = common_attn_metadata.block_table_tensor[
                    num_decodes + chunk_start : num_decodes + chunk_end
                ]

                prefill_chunks.append(
                    FP8Meta.Prefill.Chunk(
                        seq_lens=chunk_seq_lens,
                        tokens_slice=tokens_slice,
                        block_table=chunk_block_table,
                        req_start_idx=chunk_start,
                        workspace_starts=chunk_workspace_starts,
                        chunk_tot_seqlen=chunk_tot_seqlen,
                    )
                )

            prefill_workspace_starts.copy_(
                prefill_workspace_starts_cpu, non_blocking=True
            )

            fp8_metadata.prefill = FP8Meta.Prefill(
                seq_lens=prefill_seq_lens,
                request_ids=prefill_request_id,
                workspace_starts=prefill_workspace_starts,
                chunks=prefill_chunks,
            )

        if num_decodes > 0:
            # Compute decode_query_len for spec decode (uniform due to require_uniform)
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            decode_query_len = (query_start_loc_cpu[1] - query_start_loc_cpu[0]).item()

            # Use padded head count since that's what the kernel will see
            scheduler_metadata, _ = get_mla_metadata()

            kernel_meta = FlashMLASparseMetadata.FP8KernelMetadata(
                scheduler_metadata=scheduler_metadata,
                dummy_block_table=self.dummy_block_table[:num_decodes],
                cache_lens=self.max_model_len_tensor[:num_decodes],
            )
            fp8_metadata.decode = FP8Meta.Decode(
                seq_lens=common_attn_metadata.seq_lens[:num_decodes],
                kernel_metadata=kernel_meta,
                decode_query_len=decode_query_len,
            )

        return fp8_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashMLASparseMetadata:
        global _unified_kv_step_shared
        cm = common_attn_metadata
        num_tokens = cm.num_actual_tokens
        has_prefill = cm.max_query_len > (self.reorder_batch_threshold or 1)
        # On Hopper (sm90), BF16 sparse prefill pads num_heads to 64 just like
        # FP8 decode, while tiling across query tokens and skipping invalid
        # causal tails via topk_length. Use separate BF16 prefill whenever
        # workspace gather volume stays bounded relative to active query tokens.
        use_hopper_bf16_prefill = (
            has_prefill
            and not current_platform.is_device_capability_family(100)
            and cm.seq_lens_cpu_upper_bound is not None
            and int(cm.seq_lens_cpu_upper_bound.sum()) <= 16 * max(1, num_tokens)
        )
        fp8_use_mixed_batch = (
            False
            if use_hopper_bf16_prefill
            else self.num_heads < MIN_HEADS_FOR_BF16_PREFILL
        )
        fp8_extra_metadata: (
            FlashMLASparseMetadata.FP8SeparatePrefillDecode
            | FlashMLASparseMetadata.FP8KernelMetadata
            | None
        ) = None
        num_decodes = num_decode_tokens = 0
        shared = self._shared_decode_metadata(cm) if self.unified_kv_split else None
        if shared is not None:
            req_id_per_token, fp8_extra_metadata, num_decodes, num_decode_tokens = (
                shared
            )
        else:
            req_id_per_token_cpu = _req_id_per_token_host(cm.query_start_loc_cpu)
            # Zero-fill for cudagraphs
            self.req_id_per_token_buffer.fill_(0)
            self.req_id_per_token_buffer[: req_id_per_token_cpu.shape[0]].copy_(
                req_id_per_token_cpu, non_blocking=True
            )
            _req_id_storage_layout[
                self.req_id_per_token_buffer.untyped_storage().data_ptr()
            ] = tuple(int(v) for v in cm.query_start_loc_cpu.tolist())
            req_id_per_token = self.req_id_per_token_buffer[:num_tokens]

            if self.use_fp8_kv_cache:
                if fp8_use_mixed_batch:
                    fp8_extra_metadata = self._build_fp8_mixed_decode_prefill(cm)
                else:
                    fp8_extra_metadata = self._build_fp8_separate_prefill_decode(
                        cm, req_id_per_token=req_id_per_token
                    )
            if self.unified_kv_split:
                num_decodes, num_prefills, num_decode_tokens, _ = (
                    split_decodes_and_prefills(
                        cm, decode_threshold=self.reorder_batch_threshold or 1
                    )
                )
                if num_prefills == 0:
                    # Every partial-residency layer is its own KV cache group
                    # with this spec; a decode batch's metadata differs between
                    # them only in the block table and slot mapping.
                    _unified_kv_step_shared = (
                        self._step_shared_key(cm),
                        (
                            req_id_per_token,
                            fp8_extra_metadata,
                            num_decodes,
                            num_decode_tokens,
                        ),
                    )

        step_objects = getattr(self, "_pending_step_objects", None)
        if step_objects is not None:
            self._pending_step_objects = None

        unified_kv = None
        if self.unified_kv_split:
            from vllm.v1.unified_kv.sparse_mla_split import (
                build_sparse_mla_unified_kv_metadata,
            )

            unified_kv = build_sparse_mla_unified_kv_metadata(
                cm,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                req_id_per_token=req_id_per_token,
                is_valid_buffer=self.is_valid_token_buffer,
                defer_is_valid_fn=(
                    (lambda fn, item: defer_step_work(step_objects, fn, item))
                    if step_objects is not None
                    else None
                ),
            )

        metadata = FlashMLASparseMetadata(
            num_reqs=cm.num_reqs,
            max_query_len=cm.max_query_len,
            num_actual_tokens=cm.num_actual_tokens,
            max_seq_len=cm.max_seq_len,
            query_start_loc=cm.query_start_loc,
            slot_mapping=cm.slot_mapping,
            block_table=cm.block_table_tensor,
            req_id_per_token=req_id_per_token,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            fp8_extra_metadata=fp8_extra_metadata,
            fp8_use_mixed_batch=fp8_use_mixed_batch,
            unified_kv=unified_kv,
        )

        return metadata

    def build_stacked_view(
        self,
        template: FlashMLASparseMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        step_objects: dict[tuple[str, int], Any] | None = None,
    ) -> FlashMLASparseMetadata:
        """Per-layer view of a stacked family template, sharing common fields."""
        cm = common_attn_metadata
        fp8 = template.fp8_extra_metadata
        FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
        if isinstance(fp8, FP8Meta) and fp8.prefill is not None:
            chunks = [
                FP8Meta.Prefill.Chunk(
                    seq_lens=c.seq_lens,
                    tokens_slice=c.tokens_slice,
                    block_table=cm.block_table_tensor[
                        fp8.num_decodes + c.req_start_idx : fp8.num_decodes
                        + c.req_start_idx
                        + len(c.seq_lens)
                    ],
                    req_start_idx=c.req_start_idx,
                    workspace_starts=c.workspace_starts,
                    chunk_tot_seqlen=c.chunk_tot_seqlen,
                )
                for c in fp8.prefill.chunks
            ]
            fp8 = FP8Meta(
                num_decodes=fp8.num_decodes,
                num_prefills=fp8.num_prefills,
                num_decode_tokens=fp8.num_decode_tokens,
                num_prefill_tokens=fp8.num_prefill_tokens,
                prefill=FP8Meta.Prefill(
                    seq_lens=fp8.prefill.seq_lens,
                    request_ids=fp8.prefill.request_ids,
                    workspace_starts=fp8.prefill.workspace_starts,
                    chunks=chunks,
                ),
                decode=fp8.decode,
            )

        ukv_t = template.unified_kv
        unified_kv = None
        if self.unified_kv_split and ukv_t is not None:
            from vllm.v1.unified_kv.sparse_mla_split import (
                SparseMLAUnifiedKVMetadata,
                _flush_is_valid,
            )

            nd_tokens = ukv_t.num_decode_tokens
            is_valid = self.is_valid_token_buffer[:nd_tokens]
            if step_objects is not None:
                defer_step_work(
                    step_objects,
                    _flush_is_valid,
                    (cm.slot_mapping[:nd_tokens], is_valid),
                )
            else:
                torch.ge(cm.slot_mapping[:nd_tokens], 0, out=is_valid)
            unified_kv = SparseMLAUnifiedKVMetadata(
                num_decodes=ukv_t.num_decodes,
                num_decode_tokens=nd_tokens,
                token_to_req=ukv_t.token_to_req,
                is_valid=is_valid,
                seq_lens=ukv_t.seq_lens,
                request_ids=ukv_t.request_ids,
                request_generations=ukv_t.request_generations,
                prompt_lens=ukv_t.prompt_lens,
                seq_lens_cpu=ukv_t.seq_lens_cpu,
                token_request_ids=ukv_t.token_request_ids,
                token_request_generations=ukv_t.token_request_generations,
                worker_lru=ukv_t.worker_lru,
                group_idx=cm.unified_kv_group_idx,
                row_index_map=ukv_t.row_index_map,
                mirror_requests=ukv_t.mirror_requests,
                block_table_cpu=cm.unified_kv_block_table_cpu,
                block_table_gpu=cm.unified_kv_block_table_gpu,
                block_table_row_lens=cm.unified_kv_block_table_row_lens,
            )

        return replace_metadata(
            template,
            slot_mapping=cm.slot_mapping,
            block_table=cm.block_table_tensor,
            fp8_extra_metadata=fp8,
            unified_kv=unified_kv,
        )

    steady_decode_refresh_multi_layout: ClassVar[bool] = True

    def supports_steady_decode_refresh(self, metadata: FlashMLASparseMetadata) -> bool:
        """Only a uniform pure decode build (single-token or MTP) is reproducible.

        Everything a decode build derives from the batch shape is constant
        across steady steps: the req-id-per-token buffer contents, the
        FlashMLA scheduler metadata (planned lazily from topk, token and head
        counts, with constant cache lengths) and the mixed/separate decode
        layout. The per-step inputs it reads — seq_lens, slot_mapping and the
        block table — are views of persistent buffers the runner updates in
        place, so last step's views already see this step's values.
        """
        cls = type(self)
        if cls.build is not FlashMLASparseMetadataBuilder.build:
            return False
        if (
            metadata.max_query_len > (self.reorder_batch_threshold or 1)
            or metadata.num_actual_tokens != metadata.num_reqs * metadata.max_query_len
        ):
            return False
        fp8 = metadata.fp8_extra_metadata
        if isinstance(fp8, FlashMLASparseMetadata.FP8SeparatePrefillDecode):
            if fp8.num_prefills > 0 or fp8.decode is None:
                return False
        elif fp8 is not None and not isinstance(
            fp8, FlashMLASparseMetadata.FP8KernelMetadata
        ):
            return False
        if self.unified_kv_split:
            ukv = metadata.unified_kv
            if ukv is None or ukv.num_decodes != metadata.num_reqs:
                return False
        elif metadata.unified_kv is not None:
            return False
        return True

    def refresh_steady_decode(
        self,
        metadata: FlashMLASparseMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        step_objects: dict[tuple[str, int], Any],
    ) -> FlashMLASparseMetadata | None:
        """Renew the per-step fields across steady and PP-cadence layouts."""
        cm = common_attn_metadata
        storage_ptr = metadata.req_id_per_token.untyped_storage().data_ptr()
        buf_key = ("flashmla_req_id_per_token", storage_ptr)
        if buf_key not in step_objects:
            step_objects[buf_key] = True
            layout = tuple(int(v) for v in cm.query_start_loc_cpu.tolist())
            if _req_id_storage_layout.get(storage_ptr) != layout:
                req_id_per_token_cpu = _req_id_per_token_host(cm.query_start_loc_cpu)
                n_copy = min(
                    req_id_per_token_cpu.shape[0], metadata.req_id_per_token.shape[0]
                )
                metadata.req_id_per_token.zero_()
                metadata.req_id_per_token[:n_copy].copy_(
                    req_id_per_token_cpu[:n_copy],
                    non_blocking=True,
                )
                _req_id_storage_layout[storage_ptr] = layout
        unified_kv = metadata.unified_kv
        if self.unified_kv_split:
            if unified_kv is None:
                return None
            from vllm.v1.unified_kv.sparse_mla_split import (
                build_sparse_mla_unified_kv_metadata,
            )

            unified_kv = build_sparse_mla_unified_kv_metadata(
                cm,
                num_decodes=unified_kv.num_decodes,
                num_decode_tokens=unified_kv.num_decode_tokens,
                req_id_per_token=metadata.req_id_per_token,
                is_valid_buffer=self.is_valid_token_buffer,
                defer_is_valid_fn=lambda fn, item: defer_step_work(
                    step_objects, fn, item
                ),
            )
            if unified_kv is None:
                return None
        return replace_metadata(
            metadata,
            max_seq_len=cm.max_seq_len,
            unified_kv=unified_kv,
        )


class FlashMLASparseImpl(SparseMLAAttentionImpl[FlashMLASparseMetadata]):
    @staticmethod
    def _compute_fp8_decode_padded_heads(num_heads: int) -> int:
        # FP8 decode kernel only supports h_q = 64 or 128
        # Compute padded head count for decode
        return 64 if num_heads <= 64 else 128

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_lora_rank: int = mla_args["kv_lora_rank"]
        self.softmax_scale = scale
        # The indexer carries the shared buffer for normal layers and tests;
        # the explicitly-passed buffer covers backbone skip layers, whose
        # indexer is not constructed (see deepseek_v2.py).
        self.topk_indices_buffer: torch.Tensor | None = (
            indexer.topk_indices_buffer if indexer is not None else topk_indices_buffer
        )
        # Prefill BF16 kernel requires 64 on Hopper, 128 on Blackwell
        self.prefill_padding = (
            128 if current_platform.is_device_capability_family(100) else 64
        )
        self.fp8_decode_padded_heads = self._compute_fp8_decode_padded_heads(num_heads)
        self._unified_kv_decoder: SparseMLAUnifiedKVDecoder | None = None
        self._fp8_mixed_segment_graphs: LayoutGraphCache | None = None
        self._fp8_q_padded_buffer: torch.Tensor | None = None
        self._fp8_attn_out_buffer: torch.Tensor | None = None

        vllm_config = get_current_vllm_config()
        self._enforce_eager = bool(vllm_config.model_config.enforce_eager)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        q_concat_shape = (max_tokens, num_heads, head_size)
        if is_quantized_kv_cache(kv_cache_dtype):
            assert kv_cache_dtype == "fp8_ds_mla", (
                "FlashMLA Sparse Attention backend fp8 only supports "
                "fp8_ds_mla kv-cache dtype"
            )

        if kv_cache_dtype == "fp8_ds_mla":
            # Reserve workspace during initialization
            assert vllm_config is not None and vllm_config.model_config is not None
            prefill_workspace_size = get_prefill_workspace_size(
                vllm_config.model_config.max_model_len
            )
            self.prefill_workspace_shape = (prefill_workspace_size, head_size)
            self.q_concat_buffer, self.prefill_bf16_workspace = (
                current_workspace_manager().get_simultaneous(
                    (q_concat_shape, torch.bfloat16),
                    (self.prefill_workspace_shape, torch.bfloat16),
                )
            )
        else:
            (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
                (q_concat_shape, torch.bfloat16),
            )

    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
    ) -> torch.Tensor:
        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        topk_indices, topk_length = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )

        return self._bf16_flash_mla_kernel(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length,
        )

    def _forward_fp8_kv_separate_prefill_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
    ) -> torch.Tensor:
        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)
        num_decodes = fp8_metadata.num_decodes

        prefill_request_ids = None
        prefill_workspace_starts = None
        has_prefill_workspace = False
        if fp8_metadata.prefill is not None:
            prefill_request_ids = fp8_metadata.prefill.request_ids
            prefill_workspace_starts = fp8_metadata.prefill.workspace_starts
            has_prefill_workspace = True

        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        # For FP8 cache: prefill uses workspace mapping (upconverted to BF16)
        # For BF16 cache: always use global cache slots (no workspace)
        # prefill_workspace_starts has been adjusted in-place per chunk so
        # prefill indices automatically come out chunk-local
        topk_indices, topk_length = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=has_prefill_workspace,
            prefill_workspace_request_ids=prefill_request_ids,
            prefill_workspace_starts=prefill_workspace_starts,
            return_valid_counts=True,
        )

        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)

        def _fp8_decode(
            q: torch.Tensor,
            topk_indices: torch.Tensor,
        ) -> torch.Tensor:
            # Reshape q: (num_decode_tokens, num_heads, head_dim)
            #         -> (num_decodes, seq_len, num_heads, head_dim)
            q = reshape_query_for_spec_decode(q, num_decodes)
            seq_len = q.shape[1]
            # Reshape topk_indices: (num_decode_tokens, topk)
            #                    -> (num_decodes, seq_len, topk)
            topk_indices = topk_indices.view(num_decodes, seq_len, -1)
            assert fp8_metadata.decode is not None
            attn_out, _ = self._fp8_flash_mla_kernel(
                q=q,
                kv_c_and_k_pe_cache=kv_c_and_k_pe_cache,
                topk_indices=topk_indices,
                kernel_metadata=fp8_metadata.decode.kernel_metadata,
            )
            # Reshape output: (num_decodes, seq_len, num_heads, head_dim_v)
            #              -> (num_decode_tokens, num_heads, head_dim_v)
            return reshape_attn_output_for_spec_decode(attn_out)

        num_decode_tokens = fp8_metadata.num_decode_tokens
        num_prefill_tokens = fp8_metadata.num_prefill_tokens

        # Pure decode: direct call without allocation
        if num_decode_tokens > 0 and num_prefill_tokens == 0:
            assert fp8_metadata.decode is not None
            attn_out = _fp8_decode(q, topk_indices)
        else:
            # Mixed or pure prefill: allocate output tensor
            attn_out = q.new_empty(
                (attn_metadata.num_actual_tokens, self.num_heads, self.kv_lora_rank),
                dtype=q.dtype,
                device=q.device,
            )

            if num_decode_tokens > 0:
                attn_out[:num_decode_tokens] = _fp8_decode(
                    q[:num_decode_tokens],
                    topk_indices[:num_decode_tokens],
                )

            assert fp8_metadata.prefill is not None
            for chunk in fp8_metadata.prefill.chunks:
                chunk_workspace = self.prefill_bf16_workspace[: chunk.chunk_tot_seqlen]
                ops.cp_gather_and_upconvert_fp8_kv_cache(
                    kv_c_and_k_pe_cache,
                    chunk_workspace,
                    chunk.block_table,
                    chunk.seq_lens,
                    chunk.workspace_starts,
                    len(chunk.block_table),
                )

                chunk_q = q[chunk.tokens_slice]
                chunk_topk_indices_workspace = topk_indices[chunk.tokens_slice]
                chunk_topk_length = topk_length[chunk.tokens_slice]

                attn_out[chunk.tokens_slice] = self._bf16_flash_mla_kernel(
                    chunk_q,
                    chunk_workspace,
                    chunk_topk_indices_workspace,
                    chunk_topk_length,
                )

        return attn_out

    def _forward_fp8_kv_mixed_batch(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
    ) -> torch.Tensor:
        """Mixed batch FP8 forward path that treats all tokens as one batch.

        This is equivalent to main branch's approach and avoids the BF16
        prefill kernel which has head padding overhead when num_heads is small.
        Used when use_mixed_batch is True.
        """
        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        topk_indices = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
        )

        assert attn_metadata.fp8_extra_metadata is not None
        assert isinstance(
            attn_metadata.fp8_extra_metadata, FlashMLASparseMetadata.FP8KernelMetadata
        )
        fp8_metadata = attn_metadata.fp8_extra_metadata

        _attn_out, _ = self._fp8_flash_mla_kernel(
            q=q.unsqueeze(0),  # unsqueeze to add batch_dim: (T, H, D) -> (1, T, H, D)
            kv_c_and_k_pe_cache=kv_c_and_k_pe_cache,
            topk_indices=topk_indices.unsqueeze(0),  # (T, topk) -> (1, T, topk)
            kernel_metadata=fp8_metadata,
        )

        # Output is (1, T, H, D_v), squeeze back to (T, H, D_v)
        return _attn_out.squeeze(0)

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q shape: (batch, seq_len, num_heads, head_dim)
        actual_num_heads = q.size(2)
        padded_num_heads = self.fp8_decode_padded_heads

        # Pad query if needed (kernel only supports h_q = 64 or 128)
        if actual_num_heads < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for FP8 sparse decode kernel"
            )
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_num_heads, q.size(3)))
            q_padded[:, :, :actual_num_heads, :] = q
            q = q_padded

        out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
        )

        # Slice output back to actual head count if we padded
        if actual_num_heads < padded_num_heads:
            out = out[:, :, :actual_num_heads, :]

        return out, lse

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        # NOTE(Chen): kernel requires num_local_head to be a multiple of
        # 64 on hopper and 128 on blackwell
        if self.num_heads % self.prefill_padding != 0:
            assert self.prefill_padding % self.num_heads == 0
            logger.warning_once(
                f"Padding num_heads from {self.num_heads} to "
                f"{self.prefill_padding} for BF16 sparse prefill kernel"
            )
            q_padded = q.new_empty((q.shape[0], self.prefill_padding, q.shape[2]))
            q_padded[:, : self.num_heads, :] = q
            q = q_padded

        topk_indices = topk_indices.view(num_tokens, 1, -1)
        output = flash_mla_sparse_fwd(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            self.softmax_scale,
            topk_length=topk_length,
        )[0]

        output = output[:, : self.num_heads, :]
        return output

    def _unified_kv_decoder_for(
        self, layer: AttentionLayer
    ) -> "SparseMLAUnifiedKVDecoder":
        decoder = self._unified_kv_decoder
        if decoder is None:
            from vllm.v1.unified_kv.sparse_mla_split import (
                SparseMLAUnifiedKVDecoder,
            )

            decoder = SparseMLAUnifiedKVDecoder(
                layer.layer_name,  # type: ignore[attr-defined]
                self.softmax_scale,
                self.fp8_decode_padded_heads,
            )
            self._unified_kv_decoder = decoder
        return decoder

    def _forward_unified_kv_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        ukv = attn_metadata.unified_kv
        assert ukv is not None
        if ukv.num_decode_tokens != q.shape[0]:
            raise NotImplementedError(
                "Unified KV partial residency serves decode-only batches; got "
                f"{q.shape[0] - ukv.num_decode_tokens} prefill tokens."
            )
        decoder = self._unified_kv_decoder_for(layer)
        out = decoder.forward(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            attn_metadata.block_table,
            attn_metadata.req_id_per_token,
            attn_metadata.block_size,
            ukv,
        )
        if out is None:
            # A peer-fetch fault aborts this step on every rank after the
            # forward pass; the output is discarded.
            return q.new_zeros((q.shape[0], self.num_heads, self.kv_lora_rank))
        return out

    def begin_mqa(
        self,
        num_tokens: int,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> None:
        """Publish the Unified KV split decode's fetch before the Q projection.

        The fetch needs only the indexer's top-k, so issuing it here lets the
        Q absorption and concat overlap the transfer.
        """
        ukv = attn_metadata.unified_kv
        if (
            not _UKV_EARLY_FETCH
            or ukv is None
            or self.kv_cache_dtype != "fp8_ds_mla"
            or ukv.num_decode_tokens != num_tokens
        ):
            return
        assert self.topk_indices_buffer is not None
        self._unified_kv_decoder_for(layer).begin(
            num_tokens,
            kv_c_and_k_pe_cache,
            self.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            attn_metadata.req_id_per_token,
            attn_metadata.block_size,
            ukv,
        )

    def begin_mqa_early_before_qkv(
        self,
        num_tokens: int,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> torch.cuda.Stream | None:
        """Launch Unified KV DPM ahead of _project_qkv on shared-indexer layers."""
        ukv = attn_metadata.unified_kv
        if (
            not _UKV_EARLY_FETCH
            or ukv is None
            or self.kv_cache_dtype != "fp8_ds_mla"
            or ukv.num_decode_tokens != num_tokens
            or self.topk_indices_buffer is None
        ):
            return None
        return self._unified_kv_decoder_for(layer).begin_and_launch_early(
            num_tokens,
            kv_c_and_k_pe_cache,
            self.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            attn_metadata.req_id_per_token,
            attn_metadata.block_size,
            ukv,
        )

    def begin_mqa_early_on_side_stream(
        self,
        num_tokens: int,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
        join_ev: torch.cuda.Event,
    ) -> bool:
        """Launch Unified KV DPM on the current side stream after indexer()."""
        ukv = attn_metadata.unified_kv
        if (
            not _UKV_EARLY_FETCH
            or ukv is None
            or self.kv_cache_dtype != "fp8_ds_mla"
            or ukv.num_decode_tokens != num_tokens
            or self.topk_indices_buffer is None
        ):
            return False
        return self._unified_kv_decoder_for(layer).begin_and_launch_on_side_stream(
            num_tokens,
            kv_c_and_k_pe_cache,
            self.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            attn_metadata.req_id_per_token,
            attn_metadata.block_size,
            ukv,
            join_ev,
        )

    def unified_kv_decode_q_target(
        self,
        num_tokens: int,
        num_heads: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> torch.Tensor | None:
        """The persistent buffer :meth:`forward_mqa` concats a split-decode Q into.

        Also covers non-split FP8 mixed-batch decode (e.g., MTP draft layers up
        to 128 tokens) when its FlashMLASchedMeta is initialized.
        """
        if not _UKV_DECODE_GRAPHS or self.kv_cache_dtype != "fp8_ds_mla":
            return None
        ukv = attn_metadata.unified_kv
        if ukv is not None:
            if ukv.num_decode_tokens != num_tokens:
                return None
            q_out = self._unified_kv_decoder_for(layer).padded_q_target(
                num_tokens, num_heads, dim, dtype, device
            )
            return self.q_concat_buffer[:num_tokens] if q_out is None else q_out
        fp8 = attn_metadata.fp8_extra_metadata
        if (
            attn_metadata.fp8_use_mixed_batch
            and isinstance(fp8, FlashMLASparseMetadata.FP8KernelMetadata)
            and fp8.scheduler_metadata.have_initialized
            and not self._enforce_eager
            and 0 < num_tokens <= 128
            and num_tokens <= self.q_concat_buffer.shape[0]
            and attn_metadata.req_id_per_token.is_contiguous()
            and attn_metadata.block_table.is_contiguous()
        ):
            return self.q_concat_buffer[:num_tokens]
        return None

    def forward_mqa_fused(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
        *,
        pre: Callable[[], None],
        post: Callable[[torch.Tensor], None],
        tensors: tuple[torch.Tensor, ...],
    ) -> bool:
        """Split-decode ``q`` with the caller's ``pre`` (writes ``q``) and
        ``post`` (consumes the attention output) in one segment graph.

        ``q`` is the :meth:`unified_kv_decode_q_target` buffer; ``pre`` and
        ``post`` touch only ``tensors`` besides it and the output. Returns
        False, having run nothing, when the split decode keeps them apart.
        """
        if not _UKV_FUSED_SEGMENT:
            return False
        if attn_metadata.unified_kv is None:
            fp8 = attn_metadata.fp8_extra_metadata
            if not (
                attn_metadata.fp8_use_mixed_batch
                and isinstance(fp8, FlashMLASparseMetadata.FP8KernelMetadata)
                and fp8.scheduler_metadata.have_initialized
            ):
                return False
            assert self.topk_indices_buffer is not None
            num_tokens = q.shape[0]
            topk_slice = self.topk_indices_buffer[:num_tokens]
            actual_h = q.size(1)
            padded_h = self.fp8_decode_padded_heads
            if self._fp8_mixed_segment_graphs is None:
                self._fp8_mixed_segment_graphs = LayoutGraphCache(
                    f"{layer.layer_name} fp8_mixed_decode_segment"
                )
            if actual_h < padded_h:
                if (
                    self._fp8_q_padded_buffer is None
                    or self._fp8_q_padded_buffer.shape[1] < num_tokens
                ):
                    cap = max(128, num_tokens)
                    self._fp8_q_padded_buffer = q.new_zeros(
                        (1, cap, padded_h, q.size(2))
                    )
                    self._fp8_attn_out_buffer = q.new_empty((1, cap, padded_h, 512))
                q_4d = self._fp8_q_padded_buffer[:, :num_tokens]
                out_4d = self._fp8_attn_out_buffer[:, :num_tokens]
            else:
                if (
                    self._fp8_attn_out_buffer is None
                    or self._fp8_attn_out_buffer.shape[1] < num_tokens
                ):
                    cap = max(128, num_tokens)
                    self._fp8_attn_out_buffer = q.new_empty((1, cap, actual_h, 512))
                q_4d = q.unsqueeze(0)
                out_4d = self._fp8_attn_out_buffer[:, :num_tokens]

            k_cache_view = kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2)

            def _segment() -> None:
                pre()
                global_topk = triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token,
                    attn_metadata.block_table,
                    topk_slice,
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk_slice.shape[1],
                )
                if actual_h < padded_h:
                    q_4d[:, :, :actual_h, :].copy_(q.unsqueeze(0))
                flash_mla_with_kvcache(
                    q=q_4d,
                    k_cache=k_cache_view,
                    block_table=fp8.dummy_block_table,
                    head_dim_v=512,
                    cache_seqlens=fp8.cache_lens,
                    tile_scheduler_metadata=fp8.scheduler_metadata,
                    is_fp8_kvcache=True,
                    indices=global_topk.unsqueeze(0),
                    softmax_scale=self.softmax_scale,
                    out=out_4d,
                )
                attn_out = (
                    out_4d[0, :, :actual_h, :]
                    if actual_h < padded_h
                    else out_4d.squeeze(0)
                )
                post(attn_out)

            seg_tensors = (
                q,
                kv_c_and_k_pe_cache,
                topk_slice,
                attn_metadata.req_id_per_token,
                attn_metadata.block_table,
                fp8.scheduler_metadata.tile_scheduler_metadata,
                fp8.scheduler_metadata.num_splits,
                *tensors,
            )
            self._fp8_mixed_segment_graphs.run(
                _segment, seg_tensors, (attn_metadata.block_size,)
            )
            return True
        from vllm.v1.unified_kv.sparse_mla_split import SegmentIO

        assert self.topk_indices_buffer is not None
        num_tokens = q.shape[0]
        out = self._unified_kv_decoder_for(layer).forward(
            q,
            kv_c_and_k_pe_cache,
            self.topk_indices_buffer[:num_tokens],
            attn_metadata.block_table,
            attn_metadata.req_id_per_token,
            attn_metadata.block_size,
            attn_metadata.unified_kv,
            io=SegmentIO(pre, post, tensors),
        )
        if out is None:
            # A peer-fetch fault aborts this step on every rank after the
            # forward pass; the output is discarded.
            post(q.new_zeros((num_tokens, self.num_heads, self.kv_lora_rank)))
        return True

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode

        use_fp8_cache = self.kv_cache_dtype == "fp8_ds_mla"
        unified_kv_decode = attn_metadata.unified_kv is not None and use_fp8_cache

        # Concatenate q if it's a tuple (ql_nope, q_pe)
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q_out = None
            if unified_kv_decode:
                # Concatenate straight into the split decoder's padded-Q buffer.
                q_out = self._unified_kv_decoder_for(layer).padded_q_target(
                    ql_nope.shape[0],
                    ql_nope.shape[1],
                    ql_nope.shape[2] + q_pe.shape[2],
                    ql_nope.dtype,
                    ql_nope.device,
                )
            q = self.q_concat_buffer[: ql_nope.shape[0]] if q_out is None else q_out
            ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]

        # Get topk indices
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]

        if unified_kv_decode:
            return (
                self._forward_unified_kv_decode(
                    q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, layer
                ),
                None,
            )
        if not use_fp8_cache:
            attn_out = self._forward_bf16_kv(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
            )
        elif attn_metadata.fp8_use_mixed_batch:
            attn_out = self._forward_fp8_kv_mixed_batch(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
            )
        else:
            attn_out = self._forward_fp8_kv_separate_prefill_decode(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
            )

        return attn_out, None
