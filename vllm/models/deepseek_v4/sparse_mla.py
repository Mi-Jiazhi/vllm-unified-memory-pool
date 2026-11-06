# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 FlashMLA sparse backend, metadata, and metadata builder."""

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import np_to_pinned_tensor
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    assert_no_unhandled_remote_pages,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    defer_compressed_slot_mapping,
    get_compressed_slot_mapping,
    get_compressed_slot_mapping_grouped,
)
from vllm.v1.attention.backends.utils import (
    defer_step_work,
    replace_metadata,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import AttentionSpec

# Pad C128A topk width to this alignment. 128 covers both h_q=64 (B_TOPK=64) and
# h_q=128 (B_TOPK=128). FlashMLA decode asserts extra_topk % B_TOPK == 0;
# unaligned widths (e.g. 17 = ceil(2136/128)) crash the sm100 head64 kernel.
# Padded slots stay -1 and decode_lens caps them via topk_length, so the pad is a
# no-op at kernel level. Mirrors _SPARSE_PREFILL_TOPK_ALIGNMENT in cache_utils.py.
_C128A_TOPK_ALIGNMENT = 128


class DeepseekV4FlashMLABackend(AttentionBackend):
    """DeepSeek-V4 sparse-MLA backend.

    Subclasses ``AttentionBackend`` directly (not the V3.2
    ``FlashMLASparseBackend``): DeepSeek-V4 runs its own attention layer
    (``DeepseekV4Attention``), so it does not reuse the V3.2 builder or impl, and
    only needs to declare its own metadata builder, KV-cache layout, and the
    sparse-MLA capability flags.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]
    # C4A decode splits remote selections into a staging-backed second pass.
    supports_unified_kv_remote_blocks: ClassVar[bool] = True

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        # 64/128 are the C4A main block sizes for CSA storage pages 16/32
        # (UNIFIED_KV_CSA_STORAGE_PAGE_SIZE); 256 is the default page64
        # geometry. Kernel-level page16/32 verification lives in
        # tests/models/deepseek_v4/test_csa_page16_kernels.py.
        return [64, 128, 256]

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE_DSV4"

    @staticmethod
    def get_builder_cls() -> type["DeepseekV4FlashMLAMetadataBuilder"]:
        return DeepseekV4FlashMLAMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[Any]:
        # DeepSeek-V4 runs its attention through ``DeepseekV4Attention.forward``,
        # not the generic ``Attention``/``MLAAttention`` layer, so the backend's
        # impl class is never instantiated.
        raise NotImplementedError(
            "DeepseekV4FlashMLABackend has no separate impl class; DeepSeek-V4 "
            "attention runs through DeepseekV4Attention."
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V4 layout: 448 NoPE + 64 RoPE = 512.
        return [512]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [9, 10]

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if cache_dtype_str == "fp8_ds_mla":
            # DeepseekV4 main MLA: 584B per token (448 NoPE + 128 RoPE + 8 fp8 scale).
            # head_size passed in is the semantic head_dim (512).
            return (num_blocks, block_size, 584)
        else:
            return (num_blocks, block_size, head_size)


@dataclass
class DeepseekV4FlashMLAMetadata(AttentionMetadata):
    num_reqs: int
    max_query_len: int
    max_seq_len: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor

    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    block_size: int
    topk_tokens: int
    unified_kv_request_ids: tuple[str | None, ...] | None = None
    unified_kv_request_generations: tuple[int, ...] | None = None
    unified_kv_prompt_lens: tuple[int, ...] | None = None
    unified_kv_worker_lru: object | None = None
    unified_kv_group_idx: int | None = None
    unified_kv_worker_row: object | None = None
    unified_kv_worker_patch: object | None = None
    unified_kv_worker_patch_batch: object | None = None
    unified_kv_row_index_map: object | None = None
    unified_kv_mirror_requests: object | None = None
    unified_kv_block_table_cpu: object | None = None
    unified_kv_block_table_gpu: object | None = None
    unified_kv_block_table_row_lens: object | None = None

    # Pre-computed C128A metadata (compress_ratio == 128 only).
    # Decode: global slot ids + valid-entry counts (fused from positions).
    c128a_global_decode_topk_indices: torch.Tensor | None = None
    c128a_decode_topk_lens: torch.Tensor | None = None
    # Prefill: local topk indices (used by combine_topk_swa_indices).
    c128a_prefill_topk_indices: torch.Tensor | None = None


class _StackedCompressedSlotState:
    """Per-device shared state for the stacked compressed slot mapping.

    Holds the family-wide ``[family_size, max_num_batched_tokens]`` buffer and
    the identity of the objects it was last computed from, so sibling
    per-layer builders within one step launch the grouped kernel exactly once.
    """

    def __init__(
        self,
        family_size: int,
        max_num_batched_tokens: int,
        compress_ratio: int,
        storage_block_size: int,
        device: torch.device,
    ) -> None:
        self.family_size = family_size
        self.compress_ratio = compress_ratio
        self.storage_block_size = storage_block_size
        self.buffer = torch.empty(
            (family_size, max_num_batched_tokens),
            dtype=torch.int64,
            device=device,
        )
        self.key_query_start_loc_cpu: torch.Tensor | None = None
        self.key_block_table: torch.Tensor | None = None
        self.num_tokens = -1


class DeepseekV4FlashMLAMetadataBuilder(
    AttentionMetadataBuilder[DeepseekV4FlashMLAMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Declares to the model runner that sibling groups of a stacked C4A
    # family can share one full build and receive lightweight per-layer
    # views (``build_stacked_view``).
    supports_stacked_family_build: ClassVar[bool] = True

    # One req_id_per_token buffer per device shared by every per-layer group
    # builder of this class. With Unified KV per-layer block tables, ~21 C4A
    # groups build metadata per step and the req_id_per_token content is
    # identical across all of them (same CommonAttentionMetadata), so the
    # numpy computation, pinned transfer, and GPU fill are done once per step
    # instead of once per group. The shared buffer's address is stable, which
    # keeps CUDA-graph capture working exactly like the per-builder buffers.
    _shared_req_id_buffers: ClassVar[dict[int, torch.Tensor]] = {}
    # Strong reference to the CommonAttentionMetadata.query_start_loc_cpu
    # object the shared buffer was last filled from. Holding the object (not
    # its id) makes identity comparison safe: the object cannot be garbage
    # collected while referenced, so its address cannot be recycled by a
    # later, different tensor.
    _req_id_cache_key: ClassVar[torch.Tensor | None] = None
    # The req_id_per_token values the shared buffer holds (zeros past them).
    _req_id_cache_value: ClassVar[np.ndarray | None] = None
    # Stacked C4A family compressed slot mapping: one shared buffer per
    # device, filled by a single grouped kernel launch per step for all
    # sibling per-layer groups (P1 group stacking). See
    # ``_stacked_compressed_slot_mapping``.
    _shared_stacked_compressed_state: ClassVar[
        dict[int, _StackedCompressedSlotState]
    ] = {}

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        # Classify single-token queries (plus num_speculative_tokens via
        # supports_spec_as_decode=True) as decodes; longer queries go to prefill.
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.topk_tokens = self.model_config.hf_config.index_topk

        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.req_id_per_token_buffer = torch.empty(
            (max_num_batched_tokens,), dtype=torch.int32, device=device
        )

        assert hasattr(self.kv_cache_spec, "compress_ratio")
        self.compress_ratio = self.kv_cache_spec.compress_ratio

        # Pre-allocate compressed slot mapping buffer for CUDA graph address
        # stability when compress_ratio > 1.
        if self.compress_ratio > 1:
            self.compressed_slot_mapping_buffer = torch.empty(
                max_num_batched_tokens, dtype=torch.int64, device=device
            )

        # Pre-allocate C128A topk buffers for CUDA graph address stability.
        if self.compress_ratio == 128:
            c128a_max_compressed = cdiv(
                self.model_config.max_model_len, self.compress_ratio
            )
            c128a_max_compressed = (
                cdiv(c128a_max_compressed, _C128A_TOPK_ALIGNMENT)
                * _C128A_TOPK_ALIGNMENT
            )
            # Stored so _build_c128a_metadata passes it as the kernel's
            # max_compressed_tokens, matching the buffer stride. Otherwise the
            # kernel's default 8192 iterates past row width and spills writes
            # into adjacent rows (present in both decode and prefill branches of
            # _build_c128a_topk_metadata_kernel).
            self.c128a_max_compressed = c128a_max_compressed
            self.c128a_global_decode_buffer = torch.empty(
                (max_num_batched_tokens, c128a_max_compressed),
                dtype=torch.int32,
                device=device,
            )
            self.c128a_decode_lens_buffer = torch.empty(
                max_num_batched_tokens, dtype=torch.int32, device=device
            )
            self.c128a_prefill_buffer = torch.empty(
                (max_num_batched_tokens, c128a_max_compressed),
                dtype=torch.int32,
                device=device,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV4FlashMLAMetadata:
        cm = common_attn_metadata
        if cm.block_table_by_layer is not None:
            cm = cm.for_layer(self.layer_names[0])
        self._assert_remote_pages_handled(cm)
        num_tokens = cm.num_actual_tokens
        req_id_per_token = self._shared_req_id_per_token(cm, num_tokens)

        slot_mapping = cm.slot_mapping
        if self.compress_ratio > 1:
            slot_mapping = self._compressed_slot_mapping(cm, num_tokens)

        c128a_fields: dict[str, torch.Tensor | None] = {}
        if self.compress_ratio == 128:
            c128a_fields = self._build_c128a_metadata(cm, req_id_per_token)

        return DeepseekV4FlashMLAMetadata(
            num_reqs=cm.num_reqs,
            max_query_len=cm.max_query_len,
            max_seq_len=cm.max_seq_len,
            num_actual_tokens=cm.num_actual_tokens,
            query_start_loc=cm.query_start_loc,
            slot_mapping=slot_mapping,
            block_table=cm.block_table_tensor,
            req_id_per_token=req_id_per_token,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            unified_kv_request_ids=cm.unified_kv_request_ids,
            unified_kv_request_generations=cm.unified_kv_request_generations,
            unified_kv_prompt_lens=cm.unified_kv_prompt_lens,
            unified_kv_worker_lru=cm.unified_kv_worker_lru,
            unified_kv_group_idx=cm.unified_kv_group_idx,
            unified_kv_worker_row=cm.unified_kv_worker_row,
            unified_kv_worker_patch=cm.unified_kv_worker_patch,
            unified_kv_worker_patch_batch=cm.unified_kv_worker_patch_batch,
            unified_kv_row_index_map=cm.unified_kv_row_index_map,
            unified_kv_mirror_requests=cm.unified_kv_mirror_requests,
            unified_kv_block_table_cpu=cm.unified_kv_block_table_cpu,
            unified_kv_block_table_gpu=cm.unified_kv_block_table_gpu,
            unified_kv_block_table_row_lens=cm.unified_kv_block_table_row_lens,
            c128a_global_decode_topk_indices=c128a_fields.get(
                "c128a_global_decode_topk_indices"
            ),
            c128a_decode_topk_lens=c128a_fields.get("c128a_decode_topk_lens"),
            c128a_prefill_topk_indices=c128a_fields.get("c128a_prefill_topk_indices"),
        )

    def _assert_remote_pages_handled(self, cm: CommonAttentionMetadata) -> None:
        # C4A resolves remote sentinels through its staging-backed split pass.
        # Other compression modes still clamp block ids below, so they must
        # reject remote sentinels before that clamp can remap -1 to block 0.
        assert_no_unhandled_remote_pages(
            cm,
            supports_remote_blocks=(
                self.compress_ratio == 4
                and DeepseekV4FlashMLABackend.supports_unified_kv_remote_blocks
            ),
            backend_name=DeepseekV4FlashMLABackend.get_name(),
        )

    steady_decode_refresh_multi_layout: ClassVar[bool] = True

    def supports_steady_decode_refresh(
        self, metadata: DeepseekV4FlashMLAMetadata
    ) -> bool:
        cls = type(self)
        return (
            cls.build is DeepseekV4FlashMLAMetadataBuilder.build
            and cls.build_stacked_view
            is DeepseekV4FlashMLAMetadataBuilder.build_stacked_view
        )

    def refresh_steady_decode(
        self,
        metadata: DeepseekV4FlashMLAMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        step_objects: dict[tuple[str, int], Any],
    ) -> DeepseekV4FlashMLAMetadata | None:
        """Relaunch the position-dependent kernels of ``build``.

        ``req_id_per_token`` depends only on the unchanged query layout, but
        another layout may have refilled the shared buffer since.
        """
        cm = common_attn_metadata
        if cm.block_table_by_layer is not None:
            cm = cm.for_layer(self.layer_names[0])
        self._assert_remote_pages_handled(cm)
        req_id_per_token = self._shared_req_id_per_token(cm, cm.num_actual_tokens)
        if req_id_per_token.data_ptr() != metadata.req_id_per_token.data_ptr():
            return None
        changes: dict[str, Any] = {"max_seq_len": cm.max_seq_len}
        if self.compress_ratio > 1:
            changes["slot_mapping"] = self._compressed_slot_mapping(
                cm, cm.num_actual_tokens, step_objects
            )
        if self.compress_ratio == 128:
            c128a_fields = self._build_c128a_metadata(
                cm, metadata.req_id_per_token, step_objects
            )
            changes.update(
                c128a_global_decode_topk_indices=c128a_fields.get(
                    "c128a_global_decode_topk_indices"
                ),
                c128a_decode_topk_lens=c128a_fields.get("c128a_decode_topk_lens"),
                c128a_prefill_topk_indices=c128a_fields.get(
                    "c128a_prefill_topk_indices"
                ),
            )
        return replace_metadata(metadata, **changes)

    def _shared_req_id_per_token(
        self,
        cm: CommonAttentionMetadata,
        num_tokens: int,
    ) -> torch.Tensor:
        """req_id_per_token from the class-shared buffer, filled once per step.

        All per-layer groups in one step build from shallow copies of the
        same CommonAttentionMetadata, so ``cm.query_start_loc_cpu`` is the
        same object for every group; identity of that object is the step key.
        A step whose values match the buffer's skips the upload.
        """
        cls = type(self)
        buffer = cls._shared_req_id_buffers.get(self.device.index)
        needed = self.req_id_per_token_buffer.shape
        if buffer is None or buffer.shape[0] < needed[0]:
            # Grow on demand: the first instance to allocate must not pin the
            # size for every later (possibly larger) builder on this device.
            buffer = torch.empty(
                needed,
                dtype=torch.int32,
                device=self.device,
            )
            cls._shared_req_id_buffers[self.device.index] = buffer
            # realloc invalidated the contents
            cls._req_id_cache_key = None
            cls._req_id_cache_value = None
        if cls._req_id_cache_key is not cm.query_start_loc_cpu:
            starts = np.asarray(cm.query_start_loc_cpu, dtype=np.int32)
            seg_lengths = np.diff(starts)
            req_id_per_token = np.repeat(
                np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths
            )
            cached = cls._req_id_cache_value
            if cached is None or not np.array_equal(cached, req_id_per_token):
                # Zero-fill for cudagraphs
                buffer.fill_(0)
                buffer[: req_id_per_token.shape[0]].copy_(
                    np_to_pinned_tensor(req_id_per_token), non_blocking=True
                )
                cls._req_id_cache_value = req_id_per_token
            cls._req_id_cache_key = cm.query_start_loc_cpu
        return buffer[:num_tokens]

    def _compressed_slot_mapping(
        self,
        cm: CommonAttentionMetadata,
        num_tokens: int,
        step_objects: dict[tuple[str, int], Any] | None = None,
    ) -> torch.Tensor:
        """``step_objects``: a steady-decode refresh, which batches the
        per-group kernels of every non-stacked group into one launch."""
        stacked = self._stacked_compressed_slot_mapping(cm, num_tokens)
        if stacked is not None:
            return stacked
        if step_objects is not None:
            return defer_compressed_slot_mapping(
                step_objects,
                cm.num_actual_tokens,
                cm.query_start_loc,
                cm.seq_lens,
                cm.block_table_tensor,
                int(self.kv_cache_spec.storage_block_size),
                self.compress_ratio,
                self.compressed_slot_mapping_buffer,
                clamp=True,
            )
        return get_compressed_slot_mapping(
            cm.num_actual_tokens,
            cm.query_start_loc,
            cm.seq_lens,
            cm.block_table_tensor.clamp(min=0),
            int(self.kv_cache_spec.storage_block_size),
            self.compress_ratio,
            out=self.compressed_slot_mapping_buffer,
        )

    def _stacked_compressed_slot_mapping(
        self,
        cm: CommonAttentionMetadata,
        num_tokens: int,
    ) -> torch.Tensor | None:
        """Compressed slot mapping shared across a stacked C4A family.

        The runner tags every sibling group's CommonAttentionMetadata with the
        same stacked block-table view (same tensor object) plus its family
        position. The first builder of the step launches one grouped kernel
        covering the whole family; its siblings then just slice their row from
        the shared buffer. Object identity of the stacked view is the per-step
        cache key, mirroring ``_shared_req_id_per_token``.
        """
        cls = type(self)
        stacked_bt = cm.unified_kv_stacked_block_table
        family_size = cm.unified_kv_stacked_family_size
        group_idx = cm.unified_kv_stacked_group_idx
        if (
            stacked_bt is None
            or family_size is None
            or group_idx is None
            or family_size < 2
        ):
            return None
        storage_block_size = int(self.kv_cache_spec.storage_block_size)
        state = cls._shared_stacked_compressed_state.get(self.device.index)
        if state is None:
            state = _StackedCompressedSlotState(
                family_size=family_size,
                max_num_batched_tokens=self.compressed_slot_mapping_buffer.shape[0],
                compress_ratio=self.compress_ratio,
                storage_block_size=storage_block_size,
                device=self.device,
            )
            cls._shared_stacked_compressed_state[self.device.index] = state
        elif (
            state.family_size != family_size
            or state.compress_ratio != self.compress_ratio
            or state.storage_block_size != storage_block_size
        ):
            # A differently-shaped family owns the shared buffer; fall back
            # to the per-group path for this builder.
            return None
        if (
            state.key_query_start_loc_cpu is not cm.query_start_loc_cpu
            or state.key_block_table is not stacked_bt
            or state.num_tokens != num_tokens
        ):
            get_compressed_slot_mapping_grouped(
                family_size,
                num_tokens,
                cm.query_start_loc,
                cm.seq_lens,
                stacked_bt,
                storage_block_size,
                self.compress_ratio,
                out=state.buffer,
            )
            state.key_query_start_loc_cpu = cm.query_start_loc_cpu
            state.key_block_table = stacked_bt
            state.num_tokens = num_tokens
        return state.buffer[group_idx][:num_tokens]

    def build_stacked_view(
        self,
        template: DeepseekV4FlashMLAMetadata,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> DeepseekV4FlashMLAMetadata:
        """Per-layer view of a family template, sharing every common field.

        The runner does one full ``build`` for the representative group of a
        stacked C4A family, then calls this for each sibling: the block table,
        compressed slot mapping, group index, and the admission block-table
        tensors are per-layer. The compressed slot mapping slice is a cache hit
        (the representative's build already launched the grouped kernel for the
        whole family).
        """
        cm = common_attn_metadata
        if self.compress_ratio > 1:
            slot_mapping = self._compressed_slot_mapping(
                cm, cm.num_actual_tokens
            )
        else:
            slot_mapping = cm.slot_mapping
        return replace_metadata(
            template,
            block_table=cm.block_table_tensor,
            slot_mapping=slot_mapping,
            unified_kv_group_idx=cm.unified_kv_group_idx,
            unified_kv_block_table_cpu=cm.unified_kv_block_table_cpu,
            unified_kv_block_table_gpu=cm.unified_kv_block_table_gpu,
            unified_kv_block_table_row_lens=cm.unified_kv_block_table_row_lens,
        )

    def _build_c128a_metadata(
        self,
        cm: CommonAttentionMetadata,
        req_id_per_token: torch.Tensor,
        step_objects: dict[tuple[str, int], Any] | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Pre-compute C128A topk indices for DeepseekV4 (compress_ratio >= 128).

        ``step_objects``: a steady-decode refresh, whose decode-only kernels of
        every C128A group run as one launch at the step's flush.
        """
        # Must match SWA's decode split (no `require_uniform=True`) so
        # `c128a_global_decode_topk_indices.shape[0]` lines up with q in
        # `_forward_decode`. The per-token C128A kernel handles non-uniform
        # query lengths.
        (num_decodes, _, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                cm,
                decode_threshold=self.reorder_batch_threshold or 1,
            )
        )

        num_total = num_decode_tokens + num_prefill_tokens
        if num_total == 0:
            return {}

        assert cm.positions is not None, (
            "positions is required for C128A metadata build"
        )
        block_size = self.kv_cache_spec.block_size // self.compress_ratio
        if step_objects is not None and num_prefill_tokens == 0:
            global_decode_buffer = self.c128a_global_decode_buffer
            decode_lens_buffer = self.c128a_decode_lens_buffer
            block_table = cm.block_table_tensor[:num_decodes]
            slot_mapping = cm.slot_mapping
            assert block_table.stride(1) == 1 and slot_mapping.dtype == torch.int64
            row = (
                global_decode_buffer.data_ptr(),
                global_decode_buffer.stride(0),
                decode_lens_buffer.data_ptr(),
                block_table.data_ptr(),
                block_table.stride(0),
                slot_mapping.data_ptr(),
                block_size,
                self.c128a_max_compressed,
            )
            # The tensors ride along so their memory outlives the flush.
            defer_step_work(
                step_objects,
                _flush_c128a_decode_topk,
                (
                    cm.positions,
                    req_id_per_token,
                    num_decode_tokens,
                    self.compress_ratio,
                    row,
                    (block_table, slot_mapping),
                ),
            )
            return {
                "c128a_global_decode_topk_indices": global_decode_buffer[
                    :num_decode_tokens
                ].view(num_decode_tokens, 1, -1),
                "c128a_decode_topk_lens": decode_lens_buffer[:num_decode_tokens],
            }
        global_decode, decode_lens, prefill_local = build_c128a_topk_metadata(
            cm.positions[:num_total],
            self.compress_ratio,
            num_decode_tokens,
            req_id_per_token,
            cm.block_table_tensor[:num_decodes],
            block_size,
            cm.slot_mapping,
            self.c128a_global_decode_buffer,
            self.c128a_decode_lens_buffer,
            self.c128a_prefill_buffer,
            max_compressed_tokens=self.c128a_max_compressed,
        )

        result: dict[str, torch.Tensor | None] = {}
        if num_decode_tokens > 0:
            result["c128a_global_decode_topk_indices"] = global_decode.view(
                num_decode_tokens, 1, -1
            )
            result["c128a_decode_topk_lens"] = decode_lens
        if num_prefill_tokens > 0:
            result["c128a_prefill_topk_indices"] = prefill_local
        return result


def build_c128a_topk_metadata(
    positions: torch.Tensor,
    compress_ratio: int,
    num_decode_tokens: int,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    slot_mapping: torch.Tensor,
    global_decode_buffer: torch.Tensor,
    decode_lens_buffer: torch.Tensor,
    prefill_buffer: torch.Tensor,
    max_compressed_tokens: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single kernel for all C128A tokens (decode + prefill).

    Decode tokens: position → block_table lookup → global slot ids + topk_lens.
    Prefill tokens: position → local indices [0, ..., n-1, -1, ...].

    Writes into pre-allocated buffers for CUDA graph address stability.
    Returns slices of the buffers.
    """
    num_tokens = positions.shape[0]
    num_prefill_tokens = num_tokens - num_decode_tokens

    global_decode = global_decode_buffer[:num_decode_tokens]
    decode_lens = decode_lens_buffer[:num_decode_tokens]
    prefill_local = prefill_buffer[:num_prefill_tokens]

    if num_tokens == 0:
        return global_decode, decode_lens, prefill_local

    _build_c128a_topk_metadata_kernel[(num_tokens,)](
        global_decode_buffer,
        global_decode_buffer.stride(0),
        decode_lens_buffer,
        prefill_buffer,
        prefill_buffer.stride(0),
        positions,
        compress_ratio,
        max_compressed_tokens,
        num_decode_tokens,
        token_to_req_indices,
        block_table,
        block_table.stride(0),
        block_size,
        slot_mapping,
        BLOCK_SIZE=1024,
    )
    return global_decode, decode_lens, prefill_local


@triton.jit
def _build_c128a_topk_metadata_kernel(
    # Decode outputs
    global_decode_ptr,
    global_decode_stride,
    decode_lens_ptr,
    # Prefill output
    prefill_local_ptr,
    prefill_local_stride,
    # Inputs
    positions_ptr,
    compress_ratio,
    max_compressed_tokens,
    num_decode_tokens,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    slot_mapping_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    position = tl.load(positions_ptr + token_idx)
    num_compressed = (position + 1) // compress_ratio
    num_compressed = tl.minimum(num_compressed, max_compressed_tokens)
    is_decode = token_idx < num_decode_tokens

    if is_decode:
        # --- Decode: block-table lookup → global slot ids + count ---
        is_valid_token = tl.load(slot_mapping_ptr + token_idx) >= 0
        req_idx = tl.load(token_to_req_indices_ptr + token_idx)
        count = tl.zeros((), dtype=tl.int32)
        for i in range(0, max_compressed_tokens, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            mask = offset < max_compressed_tokens
            is_valid = offset < num_compressed

            block_indices = offset // block_size
            block_numbers = tl.load(
                block_table_ptr + req_idx * block_table_stride + block_indices,
                mask=mask & is_valid,
            )
            block_offsets = offset % block_size
            slot_ids = block_numbers * block_size + block_offsets
            slot_ids = tl.where(is_valid, slot_ids, -1)
            tl.store(
                global_decode_ptr + token_idx * global_decode_stride + offset,
                slot_ids,
                mask=mask,
            )
            count += tl.sum(is_valid.to(tl.int32), axis=0)

        tl.store(
            decode_lens_ptr + token_idx,
            tl.where(is_valid_token, count, 0),
        )
    else:
        # --- Prefill: write local indices ---
        pfx_idx = token_idx - num_decode_tokens
        for i in range(0, max_compressed_tokens, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            mask = offset < max_compressed_tokens
            tl.store(
                prefill_local_ptr + pfx_idx * prefill_local_stride + offset,
                tl.where(offset < num_compressed, offset, -1),
                mask=mask,
            )


@triton.jit
def _c128a_decode_topk_batched_kernel(
    positions_ptr,
    token_to_req_indices_ptr,
    compress_ratio,
    # [num_groups, 8] uint64: global decode, its row stride, decode lens,
    # block table, its row stride, slot mapping, block size, max compressed
    descriptors_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    # The decode branch of _build_c128a_topk_metadata_kernel, one program per
    # (token, group).
    token_idx = tl.program_id(0)
    descriptor = descriptors_ptr + tl.program_id(1) * 8
    global_decode_ptr = tl.load(descriptor).to(tl.pointer_type(tl.int32))
    global_decode_stride = tl.load(descriptor + 1).to(tl.int64)
    decode_lens_ptr = tl.load(descriptor + 2).to(tl.pointer_type(tl.int32))
    block_table_ptr = tl.load(descriptor + 3).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(descriptor + 4).to(tl.int64)
    slot_mapping_ptr = tl.load(descriptor + 5).to(tl.pointer_type(tl.int64))
    block_size = tl.load(descriptor + 6).to(tl.int64)
    max_compressed_tokens = tl.load(descriptor + 7).to(tl.int64)

    position = tl.load(positions_ptr + token_idx)
    num_compressed = tl.minimum((position + 1) // compress_ratio, max_compressed_tokens)
    is_valid_token = tl.load(slot_mapping_ptr + token_idx) >= 0
    req_idx = tl.load(token_to_req_indices_ptr + token_idx).to(tl.int64)
    count = tl.zeros((), dtype=tl.int32)
    for i in range(0, max_compressed_tokens, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        mask = offset < max_compressed_tokens
        is_valid = offset < num_compressed
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + offset // block_size,
            mask=mask & is_valid,
        )
        slot_ids = block_numbers * block_size + offset % block_size
        tl.store(
            global_decode_ptr + token_idx * global_decode_stride + offset,
            tl.where(is_valid, slot_ids, -1),
            mask=mask,
        )
        count += tl.sum(is_valid.to(tl.int32), axis=0)
    tl.store(decode_lens_ptr + token_idx, tl.where(is_valid_token, count, 0))


_C128A_DESCRIPTORS: dict[tuple, torch.Tensor] = {}


def _flush_c128a_decode_topk(items: list[tuple]) -> None:
    groups: dict[tuple, tuple[torch.Tensor, torch.Tensor, int, int, list]] = {}
    for positions, token_to_req, num_tokens, compress_ratio, row, _ in items:
        key = (
            positions.data_ptr(),
            token_to_req.data_ptr(),
            num_tokens,
            compress_ratio,
        )
        group = groups.get(key)
        if group is None:
            group = groups[key] = (
                positions,
                token_to_req,
                num_tokens,
                compress_ratio,
                [],
            )
        group[4].append(row)
    for positions, token_to_req, num_tokens, compress_ratio, rows in groups.values():
        key = tuple(rows)
        descriptors = _C128A_DESCRIPTORS.get(key)
        if descriptors is None:
            if len(_C128A_DESCRIPTORS) >= 16:
                _C128A_DESCRIPTORS.clear()
            descriptors = torch.tensor(rows, dtype=torch.uint64).to(positions.device)
            _C128A_DESCRIPTORS[key] = descriptors
        _c128a_decode_topk_batched_kernel[(num_tokens, len(rows))](
            positions,
            token_to_req,
            compress_ratio,
            descriptors,
            BLOCK_SIZE=1024,
        )
